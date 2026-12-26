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

#ifndef PAROSOL_ELEMENT_STATE_H
#define PAROSOL_ELEMENT_STATE_H

#include "Corners.h"
#include "Material.h"

#include <cmath>

//! Strain at the centre of a cubic element: xx, yy, zz, xy, yz, xz, with engineering shear strains.
inline void centreStrain(const double *displacement, double voxelSize, double strain[6]) {
  double gradient[3][3] = {}; // of component i along axis j, times 4 voxelSize
  for (int k = 0; k < 8; ++k)
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        gradient[i][j] += cornerOffset[k][j] ? displacement[3 * k + i] : -displacement[3 * k + i];
  const double scale = 1 / (4 * voxelSize);
  for (int i = 0; i < 3; ++i) {
    const int j = (i + 1) % 3;
    strain[i] = gradient[i][i] * scale;
    strain[3 + i] = (gradient[i][j] + gradient[j][i]) * scale;
  }
}

//! Strain, stress and what follows from them at the centre of an element.
struct ElementState {
  double strain[6], stress[6];
  double energyDensity = 0;

  ElementState(const double *displacement, double voxelSize, const Lame &m) {
    centreStrain(displacement, voxelSize, strain);
    const double volume = strain[0] + strain[1] + strain[2];
    for (int i = 0; i < 6; ++i) {
      stress[i] = i < 3 ? m.lambda * volume + 2 * m.mu * strain[i] : m.mu * strain[i];
      energyDensity += stress[i] * strain[i] / 2;
    }
  }
  double vonMises() const {
    const double *s = stress, a = s[0] - s[1], b = s[1] - s[2], c = s[2] - s[0];
    return std::sqrt((a * a + b * b + c * c) / 2 + 3 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]));
  }
  //! The uniaxial strain with the same energy.
  double effectiveStrain(double modulus) const { return std::sqrt(2 * energyDensity / modulus); }
};

#endif
