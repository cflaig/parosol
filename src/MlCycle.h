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

#ifndef MLCYCLE_H
#define MLCYCLE_H

#include "Chebyshev.h"
#include "GenericMatrix.h"
#include "JacobiSmoother.h"
#include "MlLevelCG.h"
#include "MlLevelCheb.h"
#include "MlOctreeGrid.h"
#include "OctreeGrid.h"
#include "Solver.h"

#include <Eigen/Core>

//! A class to perform an MG-Cycle

/*! This is the MG-Algorithm. Attention: The matrix must be prepared (Must have
 * included the boundaries condition)

*/

template <typename T> class MlCycle : public Solver {
public:
  /**
   * @brief Constructor of the MG-Algorithm.
   * The matrix must be prepared. This means it must have included the
   * boundaries.
   *
   * @param finegrid The grid of the finest level.
   * @param mat The matrix of the finest level.
   * @param degree Degree of the smoother
   * @param level Number of max level.
   * @param stype Smoother type (0: Chebyshev, 1: Jacobismoother)
   * @param ratio Ration of the Eigenvlaue. See Chebyshev smoother
   * @param eigenIterations Maximum adaptive spectral-estimation steps per level.
   * @param w weight parameter of the Jacobismoother
   */
  MlCycle(OctreeGrid<T> &finegrid, GenericMatrix<OctreeGrid<T>> &mat,
          int degree = 8, int level = -1, int stype = 0, double ratio = 16,
          double w = 0.61, int eigenIterations = 100);

  ~MlCycle() {
    delete _coarsegrid;
    delete _coarsemat;
    delete _solver;
    delete presmoother;
    delete postsmoother;
  }

  int Solve(Eigen::VectorXd &b, Eigen::VectorXd &x);

  const std::string Label() const { return "Multilevel solver"; }

private:
  OctreeGrid<T> &_finegrid;
  GenericMatrix<OctreeGrid<T>> &_finemat;

  int _smoothingsteps;
  int _level;
  double _w;

  Eigen::VectorXd r_fine, e_fine, r_coarse, e_coarse;

  MlOctreeGrid<T> *_coarsegrid;
  GenericMatrix<OctreeGrid<T>> *_coarsemat;
  Solver *_solver;
  Solver *presmoother;
  Solver *postsmoother;
};

template <class T>
MlCycle<T>::MlCycle(OctreeGrid<T> &finegrid, GenericMatrix<OctreeGrid<T>> &mat,
                    int degree, int level, int stype, double ratio, double w,
                    int eigenIterations)
    : _finegrid(finegrid), _finemat(mat), _level(level), _w(w) {
  // Debug output
  //	if (mat.GetPID() ==0) {
  //		COUT << "ML Level: " << level << " degree: " << degree << " w: " <<
  //w << "\n";
  //	}
  // Create coarser matrix and grid
  _coarsegrid = new MlOctreeGrid<T>(&finegrid);
  _coarsegrid->GenerateBC();
  _coarsemat = new GenericMatrix<OctreeGrid<T>>(*_coarsegrid, mat.UsesDenseElement());

  // Get local DOFS
  t_index nr_fine_dofs = _finemat.GetNrDofs();
  t_index nr_coarse_dofs = _coarsemat->GetNrDofs();

  r_fine.setZero(nr_fine_dofs);
  e_fine.setZero(nr_fine_dofs);
  r_coarse.setZero(nr_coarse_dofs);
  e_coarse.setZero(nr_coarse_dofs);

  // setting up cheb
  const int MaxIters = eigenIterations;

  if (stype == 0) {
    Chebyshev *tmpsmoother = new Chebyshev(_finemat, degree, true, r_fine,
                                           e_fine, MaxIters, 0, 0, ratio);
    presmoother = tmpsmoother;
    postsmoother = new Chebyshev(*tmpsmoother, false);
  } else {
    JacobiSmoother *tmpsmoother =
        new JacobiSmoother(_finemat, degree + level, w, true, r_fine);
    presmoother = tmpsmoother;
    postsmoother = new JacobiSmoother(*tmpsmoother, false);
  }
  if (mat.GetPID() == 0) {
    std::cout << *_coarsemat;
  }

  t_coord ld[3];
  _coarsegrid->GetLocalDim(ld);
  _coarsegrid->GetGlobalDim(ld);
  if (level == 0 || (ld[0] == 2) || (ld[1] == 2) || (ld[2] == 2))
    _solver = new MlLevelCG(*_coarsemat);
  else
    _solver = new MlCycle(*_coarsegrid, *_coarsemat, degree, level - 1, stype,
                          ratio, w, eigenIterations);

  return;
}

template <class T>
int MlCycle<T>::Solve(Eigen::VectorXd &b, Eigen::VectorXd &x) {
  long nrdofs = _finemat.GetNrDofs();

  presmoother->Solve(b, x);

  // W cycle ( cy == 2)
  for (int cy = 0; cy < 2; cy++) {
    // r = b - Ax
    _finemat.Apply(x, r_fine);
    r_fine = b - r_fine;

    // r_k = restrict(r)
    r_coarse.setZero(_coarsemat->GetNrDofs());
    _coarsegrid->Restrict(r_fine, r_coarse);
    e_coarse.setZero(_coarsemat->GetNrDofs());

    // Solve the coarse size problem
    _solver->Solve(r_coarse, e_coarse);

    // x = x + Prolongate(e)
    // Prolongate_Interpolation(*ecoarse,*rfine);
    e_fine.setZero(nrdofs);
    _coarsegrid->Prolongate(e_coarse, e_fine);

    x = x + e_fine;

    postsmoother->Solve(b, x);

  }
  for (long i = 0; i < _finemat.GetNrDofs(); i++) {
    if (_finemat.Diagonal()[i] == 0)
      x[i] = 0;
  }

  return 1;
}
#endif /* FULLGRIDMLCYCLE_H */
