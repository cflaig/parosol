/*
 * ParOSol: a parallel FE solver for trabecular bone modeling
 * Copyright (C) 2011, Cyril Flaig
 *
 * This program is free software; you can redistribute it and/or
 * modify it under the terms of the GNU General Public License
 * as published by the Free Software Foundation; either version 2
 * of the License, or (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#ifndef PAROSOL_MORTON_H
#define PAROSOL_MORTON_H

#include "Config.h"
#include <array>

/*! Morton curve: interleaves the coordinate bits, x in the lowest bit.
 *
 * A curve is a stateless type that maps node coordinates to sortable keys:
 *  - radix: a block of radix^3 consecutive keys is a cube, and the coarser
 *    grid merges such blocks;
 *  - encode, decode: coordinates to key and back;
 *  - parent: key of the coordinates divided by radix;
 *  - cellNodes: number of consecutive keys that must stay on one rank.
 *
 * incX, incY, incZ and childPosition are specific to Morton keys. The key of
 * the next node in x, y or z direction is always larger than the own key.
 */
struct Morton {
  static constexpr int radix = 2;
  static constexpr int cellNodes = 1;
  static constexpr int bitsPerAxis = 16;

  static constexpr t_octree_key encode(t_coord x, t_coord y, t_coord z) {
    return spread(x) | spread(y) << 1 | spread(z) << 2;
  }

  static constexpr std::array<t_coord, 3> decode(t_octree_key key) {
    return {compact(key), compact(key >> 1), compact(key >> 2)};
  }

  static constexpr t_octree_key parent(t_octree_key key) { return key >> 3; }

  //! Position in the block of the parent: bit 0 is x, bit 1 is y, bit 2 is z.
  static constexpr unsigned childPosition(t_octree_key key) { return key & 7; }

  static constexpr t_octree_key incX(t_octree_key key) { return inc(key, 0); }
  static constexpr t_octree_key incY(t_octree_key key) { return inc(key, 1); }
  static constexpr t_octree_key incZ(t_octree_key key) { return inc(key, 2); }

private:
  static constexpr t_octree_key axisMask = 0x249249249249L; // bits 0, 3, ... 45

  static constexpr t_octree_key spread(t_coord c) {
    t_octree_key v = c & 0xffff;
    v = (v | v << 16) & 0x0000ff0000ffL;
    v = (v | v << 8) & 0x00f00f00f00fL;
    v = (v | v << 4) & 0x0c30c30c30c3L;
    v = (v | v << 2) & axisMask;
    return v;
  }

  static constexpr t_coord compact(t_octree_key key) {
    t_octree_key v = key & axisMask;
    v = (v | v >> 2) & 0x0c30c30c30c3L;
    v = (v | v >> 4) & 0x00f00f00f00fL;
    v = (v | v >> 8) & 0x0000ff0000ffL;
    v = (v | v >> 16) & 0xffff;
    return t_coord(v);
  }

  // Set the bits of the other axes, so that the carry runs along this axis.
  static constexpr t_octree_key inc(t_octree_key key, int axis) {
    const t_octree_key own = axisMask << axis;
    return (((key | ~own) + 1) & own) | (key & ~own);
  }
};

#endif
