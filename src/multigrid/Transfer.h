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

#ifndef PAROSOL_TRANSFER_H
#define PAROSOL_TRANSFER_H

#include "BoundarySet.h"
#include <Eigen/Core>

//! Trilinear interpolation between two levels; restriction is its transpose.
class Transfer {
public:
  virtual ~Transfer() = default;
  //! coarse += P^T fine, then zero on the fixed degrees of freedom.
  virtual void Restrict(const Eigen::VectorXd &fine, Eigen::VectorXd &coarse) = 0;
  //! fine += P coarse, then zero on the fixed degrees of freedom. Sets coarse
  //! to zero on its fixed degrees of freedom and updates its ghosts.
  virtual void Prolongate(Eigen::VectorXd &coarse, Eigen::VectorXd &fine) = 0;

protected:
  static void setFixedToZero(const BoundarySet &boundary, Eigen::VectorXd &v) {
    for (t_index dof : boundary.fixed.dof)
      v[dof] = 0;
  }
};

#endif
