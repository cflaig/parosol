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

#ifndef PAROSOL_CORNERS_H
#define PAROSOL_CORNERS_H

#include "Types.h"

#include <array>

/*! Corner k of an element is at offset cornerOffset[k] from its key node:
 *
 *      7------6
 *     /|     /|
 *    4------5 |      z  y
 *    | 3----|-2      | /
 *    |/     |/       |/
 *    0------1        +--- x
 */
constexpr int cornerOffset[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
                                    {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};

//! Keys of the eight corners of the element that starts at p.
template <class Curve>
std::array<t_octree_key, 8> cornerKeys(const std::array<t_coord, 3> &p) {
  std::array<t_octree_key, 8> keys;
  for (int k = 0; k < 8; ++k)
    keys[k] = Curve::encode(p[0] + cornerOffset[k][0], p[1] + cornerOffset[k][1],
                            p[2] + cornerOffset[k][2]);
  return keys;
}

#endif
