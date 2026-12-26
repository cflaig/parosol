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

#ifndef PAROSOL_IMAGE_MODEL_H
#define PAROSOL_IMAGE_MODEL_H

#include "GridGeometry.h"
#include <cstdint>
#include <variant>
#include <vector>

//! A prescribed displacement or a load of one node in one direction.
struct NodalValue {
  t_coord x, y, z;
  short direction; //!< 0 = x, 1 = y, 2 = z
  float value;
};

/*! One number per voxel in the type of the file, since the image needs much of the
 * memory while a grid is built. */
using VoxelValues = std::variant<std::vector<float>, std::vector<std::uint16_t>, std::vector<double>>;

inline std::vector<double> toDouble(const VoxelValues &values) {
  return std::visit([](const auto &v) { return std::vector<double>(v.begin(), v.end()); }, values);
}

/*! The input problem, independent of file format and grid.
 *
 * Every rank holds the block geometry.local of the image and an arbitrary
 * part of the boundary conditions. Units are consistent, e.g. mm and MPa;
 * a reader for a file with other units converts them.
 */
struct ImageModel {
  GridGeometry geometry;
  /*! Local block, x fastest, 0 for empty voxels. The meaning is
   * geometry.material: Young's modulus or packed Lame constants. */
  VoxelValues material;
  std::vector<NodalValue> fixed;
  std::vector<NodalValue> loaded;
};

//! Interface of the file formats.
class ImageReader {
public:
  virtual ~ImageReader() = default;
  //! Reads the part of this rank. Collective.
  virtual ImageModel Read() = 0;
};

#endif
