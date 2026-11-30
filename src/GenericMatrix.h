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

#ifndef GENERICMATRIX_H
#define GENERICMATRIX_H

#include "BoundaryCondition.h"
#include "Config.h"
#include "OptLocalMatrix.h"
#include "StiffnessMatrix.h"
#include "Timing.h"
#include "Toolbox.h"
#include "fem.h"
#include <iomanip>
#include <cstdint>
#include <memory>


//! A class to perform an matrix-vector product for elasticity problem based on
//! grid

/*! The GenericMatrix class is used to multiply a vector by the global stiffness
 * matrix, whithout ever assembling the matrix. A local stiffness matrix is
 * computed. This is applied element wise to the nodes corresponding with the
 * weight of the bone. The base grid is given by a template parameter
 */

template <class Grid> class GenericMatrix : public StiffnessMatrix {
public:
  //! denseElement: multiply by the dense 24x24 element matrix instead of
  //! the symmetry-based ElementOperator (reference and benchmarking).
  GenericMatrix(Grid &grid, bool denseElement = false);

  ~GenericMatrix();

  /** The Application is done with respect to the boundary condition. The matrix
   * is not assembled This function needs communication.
   *
   *  @param [in] x input vector
   *  @param [out] y output vector
   */
  int Apply(Eigen::VectorXd &x, Eigen::VectorXd &y);

  /** This application of the matrix will not apply the boundary condition. It
   * uses the indefinite matrix. This function needs communication.
   *
   *  @param [in] x input vector
   *  @param [out] y output vector
   */
  int Apply_NoResetBoundaries(Eigen::VectorXd &x, Eigen::VectorXd &y);

  inline virtual const std::string Label() const { return ("Matrix"); }

  /// Prepares the data structure that is needed by apply
  int PrepareApply();

  //! Extract the Diagonal
  Eigen::VectorXd &Diagonal();

  Grid &GetGrid() { return _grid; }

  BoundaryCondition &GetBC() { return _grid.bc; }

  //! Get the local Number of Dofs
  t_index GetNrDofs() { return _mydofs; }

  /** Computes the dot product of the vectors based on the grid
   *  @param a first input vector
   *  @param b second input vector
   */
  double dot(Eigen::VectorXd &a, Eigen::VectorXd &b) { return _grid.dot(a, b); }

  friend std::ostream &operator<<(std::ostream &stream,
                                  const GenericMatrix &mat) {
    return mat.print_prop(stream);
  }

  int GetPID() { return MyPID; }
  bool UsesDenseElement() const { return !_element; }
  void SetVectorRandom(Eigen::VectorXd &x) {
    x.resize(GetNrDofs());
    // A fixed hash of the global node key and displacement component gives
    // the same start on every call, independent of the MPI partition.
    const auto &nodes = _grid.GetOctGrid();
    for (t_index i=0; i<GetNrDofs()/3; ++i) for (unsigned c=0; c<3; ++c) {
      std::uint64_t v = std::uint64_t(nodes[i].key) +
          0x9e3779b97f4a7c15ULL * (c+1);
      v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
      v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
      v ^= v >> 31;
      x[3*i+c] = 2.0 * double(v >> 11) * 0x1.0p-53 - 1.0;
    }
    _grid.Recv_import_Ghost(x);
    MPI_Barrier(MPI_COMM_WORLD);
    _grid.Send_import_Ghost(x);
    _grid.Wait_import_Ghost();
  }

  void PrintTimings() {
    t_timing ela = Timing.ElapsedTime("Apply");
    PCOUT(MyPID, "Applytime " << COUTTIME(ela) << std::endl)
  }

private:
  void ResetBoundaries(Eigen::VectorXd &y);
  void ApplyElementBatches(const Eigen::VectorXd &x, Eigen::VectorXd &y);
  void ApplyDenseElements(Eigen::VectorXd &x, Eigen::VectorXd &y);
  void SetBoundaries(Eigen::VectorXd &, Eigen::VectorXd &) const;

  Eigen::Matrix<double, 24, 24> *_stiffnessmatrix;
  std::unique_ptr<const ElementOperator> _element;
  double *_matprop;
  t_index _mydofs;
  Grid &_grid;
  Eigen::VectorXd *_dia;

  std::vector<double> _stored_disp;

  double _factor;

  // some print function
  std::ostream &print_mat(std::ostream &stream) const;
  std::ostream &print_prop(std::ostream &stream) const;

  int MyPID;
  Timer Timing;
};

template <class Grid>
GenericMatrix<Grid>::GenericMatrix(Grid &grid, bool denseElement)
    : _grid(grid), _dia(0), Timing(MPI_COMM_WORLD) {
  MyPID = _grid.GetPID();

  _mydofs = grid.GetNrDofs();

  // set up the local stiffness matrix
  double GridDim[3];
  int Dimension = 3;
  const int NumMaterialProps = 2;
  _matprop = new double[2];
  _matprop[0] = 1; // refernece value Emodule is linear
  extern double global_poisson_ratio;
  _matprop[1] = global_poisson_ratio;
  //_matprop[1] = 0.39;
  //_matprop[1] = _grid.poisons_ratio;
  int NumNodesPerElement = 8;
  int NumDofsPerElement = 24;
  int NumIntegrationPoints = 8;
  int SSMatrixSize = 6;
  double *coord = new double[Dimension * NumNodesPerElement];
  grid.GetRes(GridDim);
  setcoord(GridDim, coord);

  _stiffnessmatrix = new Eigen::Matrix<double, 24, 24>;
  double *tmpstiff = new double[24 * 24];

  Stiffness_Matrix(_matprop, NumMaterialProps, NumNodesPerElement,
                   NumDofsPerElement, Dimension, NumIntegrationPoints,
                   SSMatrixSize, coord,
                   tmpstiff); // TODO: not sure if this works
  for (int i = 0; i < 24 * 24; i++)
    _stiffnessmatrix->data()[i] = tmpstiff[i];
  if (!denseElement)
    _element = std::make_unique<const ElementOperator>(*_stiffnessmatrix);

  delete[] coord;
  delete[] tmpstiff;
  // double nu = 0.3;
  // if the optimized code is used, following factor has to be used. Else 1
  //_factor = (1-nu)/((1+nu)*(1-2*nu))*1000/(144*(1-nu))*GridDim[0];
  _factor = 1;

  PrepareApply();
}

template <class Grid> GenericMatrix<Grid>::~GenericMatrix() {
  delete _stiffnessmatrix;
  delete[] _matprop;
  if (_dia)
    delete _dia;
}

template <class Grid>
int GenericMatrix<Grid>::Apply(Eigen::VectorXd &x, Eigen::VectorXd &y) {
  // Store the values on boundary... replace it with 0
  ResetBoundaries(x);
  // Import needed degree of freedoms....

  // Apply the singular matrices
  Apply_NoResetBoundaries(x, y);

  // Write back the stored disp
  SetBoundaries(x, y);
  return 0;
}

template <class Grid>
int GenericMatrix<Grid>::Apply_NoResetBoundaries(Eigen::VectorXd &x,
                                                 Eigen::VectorXd &y) {
  Timing.Restart("Apply");
  // fetch the nodes of the neighbours
  _grid.Recv_import_Ghost(x);
  _grid.Send_import_Ghost(x);

  y.setZero(_mydofs);
  _grid.Wait_import_Ghost();
  _grid.Recv_export_Ghost();

  if (_element)
    ApplyElementBatches(x, y);
  else
    ApplyDenseElements(x, y);

  _grid.Send_export_Ghost(y);
  _grid.WaitAndCopy_export_Ghost(y);

  Timing.Stop("Apply");
  return 0;
}

// Gathers kElementLanes elements into one SIMD batch. Results are added back
// lane by lane, so elements sharing nodes need no special treatment.
template <class Grid>
void GenericMatrix<Grid>::ApplyElementBatches(const Eigen::VectorXd &x,
                                              Eigen::VectorXd &y) {
  ElementLanes in[24], out[24], weight = ElementLanes::Zero();
  for (auto &lanes : in)
    lanes.setZero();
  t_index nodes[kElementLanes][8];
  int count = 0;
  auto flush = [&] {
    _element->Apply(in, out, weight);
    for (int l = 0; l < count; ++l)
      for (int n = 0; n < 8; ++n)
        for (int c = 0; c < 3; ++c)
          y[3 * nodes[l][n] + c] += out[3 * n + c][l];
    count = 0;
  };

  for (_grid.initIterateOverElements(); _grid.TestIterateOverElements();
       _grid.IncIterateOverElements()) {
    _grid.SearchIndexes(nodes[count]);
    weight[count] = _factor * _grid.GetElementWeight();
    for (int n = 0; n < 8; ++n)
      for (int c = 0; c < 3; ++c)
        in[3 * n + c][count] = x[3 * nodes[count][n] + c];
    if (++count == kElementLanes)
      flush();
  }
  // Unused lanes of the last batch hold stale values and are not added back.
  if (count > 0)
    flush();
}

template <class Grid>
void GenericMatrix<Grid>::ApplyDenseElements(Eigen::VectorXd &x,
                                             Eigen::VectorXd &y) {
  Eigen::Matrix<double, 24, 1> xpref, res;
  for (_grid.initIterateOverElements(); _grid.TestIterateOverElements();
       _grid.IncIterateOverElements()) {
    _grid.GetNodalDisplacementsOfElement(x, xpref);
    res = (*_stiffnessmatrix) * xpref;
    _grid.SumInToNodalDisplacementsOfElement(
        y, res, _factor * _grid.GetElementWeight());
  }
}

template <class Grid> Eigen::VectorXd &GenericMatrix<Grid>::Diagonal() {
  if (_dia == 0) {
    _grid.Recv_export_Ghost();
    Eigen::VectorXd *diagonal = new Eigen::VectorXd(_mydofs);
    diagonal->setZero(_mydofs);

    Eigen::Matrix<double, 24, 1> res;
    for (_grid.initIterateOverElements(); _grid.TestIterateOverElements();
         _grid.IncIterateOverElements()) {
      for (int i = 0; i < 24; i++) {
        res[i] = _stiffnessmatrix->operator()(i, i);
      }
      _grid.SearchIndexes();
      _grid.SumInToNodalDisplacementsOfElement(*diagonal, res,
                                               _grid.GetElementWeight());
    }
    _grid.Send_export_Ghost(*diagonal);
    _grid.WaitAndCopy_export_Ghost(*diagonal);

    // apply fixed nodes on vec
    for (t_index i = 0; i < _grid.bc.FixedNodes_Ind.size(); ++i) {
      // 1.0 for diagonal, 0.0 for rhs
      diagonal->operator[](_grid.bc.FixedNodes_Ind[i]) = 1.0;
    }

    double d;
    // compute the pseudo invers of the diagonal. If the entry is zero than set
    // it also in the inverse to zero
    for (t_index i = 0; i < 3 * _grid.GetNrPrivateNodes(); ++i) {
      d = diagonal->operator[](i);
      diagonal->operator[](i) = d == 0 ? 0 : 1.0 / d;
    }

    // Finish inversion before posting receives of already inverted ghost values.
    _grid.Recv_import_Ghost(*diagonal);
    _grid.Send_import_Ghost(*diagonal);
    _grid.Wait_import_Ghost();
    //*diagonal = diagonal->cwise()*(*diagonal);

    _dia = diagonal;
  }
  return *_dia;
}

// Compute the indicies of the nodes affactet by the BC
template <class Grid> int GenericMatrix<Grid>::PrepareApply() {
  // local indices mapping from fixed dofs to domain map is down by bc
  _stored_disp.resize(_grid.bc.FixedNodes_Ind.size());

  return 0;
}
template <class Grid>
void GenericMatrix<Grid>::SetBoundaries(Eigen::VectorXd &y,
                                        Eigen::VectorXd &x) const {
  t_index i = 0;
  std::vector<t_index>::const_iterator it;

  for (it = _grid.bc.FixedNodes_Ind.begin();
       it != _grid.bc.FixedNodes_Ind.end(); ++it) {
    x[*it] = _stored_disp[i++];
    y[*it] = x[*it];
  }
}

//! Sets all boundary nodes (both fixed and restrained) to zero.
template <class Grid>
void GenericMatrix<Grid>::ResetBoundaries(Eigen::VectorXd &y) {
  t_index i = 0;
  std::vector<t_index>::const_iterator it;
  for (it = _grid.bc.FixedNodes_Ind.begin();
       it != _grid.bc.FixedNodes_Ind.end(); ++it) {
    _stored_disp[i++] = y[*it];
    y[*it] = 0.0;
  }
}

template <class Grid>
std::ostream &GenericMatrix<Grid>::print_mat(std::ostream &stream) const {
  for (int i = 0; i < 24; i++) {
    for (int j = 0; j < 24; j++)
      stream << std::setiosflags(std::ios::fixed) << std::setw(7)
             << std::setprecision(4) << (*_stiffnessmatrix)(i, j) << " ";
    stream << std::endl;
  }
  return stream;
}

template <class Grid>
std::ostream &GenericMatrix<Grid>::print_prop(std::ostream &stream) const {
  double GridDim[3];
  _grid.GetRes(GridDim);
  t_coord GlobalDim[3];
  _grid.GetGlobalDim(GlobalDim);
  stream << "Matrix:\n";
  stream << "   used Grid Size: " << GlobalDim[0] << ", " << GlobalDim[1]
         << ", " << GlobalDim[2] << "\n";
  stream << "   used Grid Resolution: " << GridDim[0] << ", " << GridDim[1]
         << ", " << GridDim[2] << "\n";
  stream << "   used Material properties:   E: " << _matprop[0]
         << " Poisson: " << _matprop[1] << std::endl;
  if (_element)
    stream << "   used element product: symmetric, " << kElementLanes
           << " elements per SIMD batch" << std::endl;
  else
    stream << "   used element product: dense" << std::endl;
  return stream;
}

#endif /* GENERICMATRIX_H */
