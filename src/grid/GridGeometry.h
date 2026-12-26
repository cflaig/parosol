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

#ifndef PAROSOL_GRID_GEOMETRY_H
#define PAROSOL_GRID_GEOMETRY_H

#include "Config.h"
#include "Material.h"

//! Extent and material of a voxel grid, in x, y, z order.
struct GridGeometry {
  t_coord global[3] = {}; //!< voxels of the whole image
  t_coord local[3] = {};  //!< voxels of the block read by this rank
  t_coord corner[3] = {}; //!< first voxel of this block
  double voxelSize[3] = {};
  MaterialForm material = MaterialForm::Modulus;
  double poissonRatio = 0; //!< of all elements if the nodes store only the modulus

  //! Lame constants of an element from the number stored in its node.
  Lame lame(double w) const {
    return material == MaterialForm::Modulus ? Lame::of(w, poissonRatio) : unpack(w);
  }
  double modulus(double w) const {
    return material == MaterialForm::Modulus ? w : unpack(w).modulus();
  }
  double poissonRatioOf(double w) const {
    return material == MaterialForm::Modulus ? poissonRatio : unpack(w).poissonRatio();
  }

  //! The grid that merges factor^3 voxels into one.
  GridGeometry coarsened(int factor) const {
    GridGeometry coarse = *this;
    for (int i = 0; i < 3; i++) {
      coarse.global[i] = (global[i] + factor - 1) / factor;
      coarse.local[i] = (local[i] + factor - 1) / factor;
      coarse.corner[i] = corner[i] / factor;
      coarse.voxelSize[i] = voxelSize[i] * factor;
    }
    return coarse;
  }
};

#endif
