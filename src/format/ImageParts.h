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

#ifndef PAROSOL_IMAGE_PARTS_H
#define PAROSOL_IMAGE_PARTS_H

#include "CPULayout.h"
#include "GridGeometry.h"
#include "HDF5Reader.h"

#include <cmath>
#include <string>

//! The part of n items that belongs to one of several ranks.
inline void share(HDF5Reader::Size n, int part, int parts, HDF5Reader::Size &begin, HDF5Reader::Size &count) {
  const double size = double(n) / parts;
  begin = HDF5Reader::Size(part * size);
  count = (part == parts - 1 ? n : HDF5Reader::Size((part + 1) * size)) - begin;
}

//! Block of a (z, y, x) image that one rank reads.
struct ImageBlock {
  HDF5Reader::Shape offset, count;

  explicit ImageBlock(const GridGeometry &g)
      : offset{g.corner[2], g.corner[1], g.corner[0]}, count{g.local[2], g.local[1], g.local[0]} {}
};

//! Sets the size of the image and the block of this rank.
inline void setImageSize(const HDF5Reader &file, const std::string &path, const CPULayout &layout,
                         GridGeometry &geometry) {
  const HDF5Reader::Shape size = file.shape(path); // (z, y, x)
  if (size.size() != 3)
    file.fail(path, "must have three dimensions (z, y, x)");
  for (int i = 0; i < 3; i++) {
    if (size[2 - i] < 1 || size[2 - i] > 65535)
      file.fail(path, "must have 1 to 65535 voxels along each axis");
    HDF5Reader::Size begin, count;
    share(size[2 - i], layout.CPUCoord()[i], layout.CPUGrid()[i], begin, count);
    geometry.global[i] = size[2 - i];
    geometry.corner[i] = begin;
    geometry.local[i] = count;
  }
}

//! Edge of the cubic voxels, given as one or three equal numbers.
inline double readVoxelSize(const HDF5Reader &file, const std::string &path) {
  const std::vector<double> size = file.readAll<double>(path);
  if (size.size() != 1 && size.size() != 3)
    file.fail(path, "must have one value");
  for (double h : size) {
    if (!(h > 0) || !std::isfinite(h))
      file.fail(path, "must be positive");
    // Allow the rounding of single precision numbers.
    if (std::abs(h - size[0]) > 1e-6 * size[0])
      file.fail(path, "voxels must be cubes, but the three values differ");
  }
  return size[0];
}

#endif
