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

#ifndef PAROSOL_STIFFNESS_MATRIX_H
#define PAROSOL_STIFFNESS_MATRIX_H

#include "Types.h"
#include <Eigen/Core>

/*! What the solvers know of a matrix. Vectors have the owned degrees of freedom
 * of the rank first, then ghosts, which a product updates in x. All functions
 * but GetNrDofs are collective. */
class StiffnessMatrix {
public:
  virtual ~StiffnessMatrix() = default;

  //! y = A x with the identity for the fixed degrees of freedom.
  virtual void Apply(Eigen::VectorXd &x, Eigen::VectorXd &y) = 0;
  //! y = A x without boundary conditions: the singular operator.
  virtual void ApplyUnconstrained(Eigen::VectorXd &x, Eigen::VectorXd &y) = 0;
  /*! The inverse of the diagonal, one number per node, since it is the same for all
   * directions; 0 for nodes without elements. It does not know the fixed degrees
   * of freedom, whose residual is always zero. */
  virtual const Eigen::VectorXd &InverseDiagonal() = 0;

  //! Length of the vectors on this rank.
  virtual t_index GetNrDofs() = 0;
  //! Over all ranks.
  virtual double dot(Eigen::VectorXd &a, Eigen::VectorXd &b) = 0;
  //! The same reproducible numbers for any number of ranks, zero for the fixed ones.
  virtual void SetVectorRandom(Eigen::VectorXd &x) = 0;
};

#endif
