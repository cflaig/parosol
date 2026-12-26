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

#ifndef PAROSOL_ELASTICITY_OPERATOR_H
#define PAROSOL_ELASTICITY_OPERATOR_H

#include "Config.h"
#include "ElementOperator.h"
#include "StiffnessMatrix.h"
#include "Timing.h"
#include "Toolbox.h"
#include "fem.h"

#include <Eigen/Core>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>

/*! Matrix-free global stiffness matrix.
 *
 * All elements have the same shape and Poisson's ratio, so one element
 * matrix, scaled by Young's modulus of each element, is enough. The traversal
 * moves the values between nodal vectors and elements.
 */
template <class Grid, class Traversal> class ElasticityOperator : public StiffnessMatrix {
public:
  using ElementMatrix = Eigen::Matrix<double, 24, 24>;
  using ElementVector = Eigen::Matrix<double, 24, 1>;

  //! denseElement: multiply by the dense 24x24 element matrix instead of
  //! the symmetry-based ElementOperator (reference and benchmarking).
  explicit ElasticityOperator(Grid &grid, bool denseElement = false);

  int Apply(Eigen::VectorXd &x, Eigen::VectorXd &y) override;
  void ApplyUnconstrained(Eigen::VectorXd &x, Eigen::VectorXd &y) override;
  Eigen::VectorXd &Diagonal() override;

  const std::string Label() const override { return "Matrix"; }
  t_index GetNrDofs() override { return _grid.nrDofs(); }
  double dot(Eigen::VectorXd &a, Eigen::VectorXd &b) override { return _grid.halo().dot(a, b); }
  int GetPID() override { return _grid.halo().rank(); }
  void SetVectorRandom(Eigen::VectorXd &x) override;

  Grid &grid() { return _grid; }
  const Traversal &traversal() const { return _traversal; }
  bool UsesDenseElement() const { return !_element; }

  void PrintTimings() {
    t_timing ela = _timer.ElapsedTime("Apply");
    PCOUT(GetPID(), "Applytime " << COUTTIME(ela) << std::endl)
  }

  friend std::ostream &operator<<(std::ostream &stream, const ElasticityOperator &op) {
    const GridGeometry &g = op._grid.geometry();
    return stream << "Matrix:\n   used Grid Size: " << g.global[0] << ", " << g.global[1] << ", "
                  << g.global[2] << "\n   used Grid Resolution: " << g.voxelSize[0] << ", "
                  << g.voxelSize[1] << ", " << g.voxelSize[2]
                  << "\n   used Material properties:   E: 1 Poisson: " << g.poissonRatio
                  << "\n   used element product: " << (op._element ? "symmetric" : "dense")
                  << std::endl;
  }

private:
  Grid &_grid;
  Traversal _traversal;
  ElementMatrix _stiffness; // for Young's modulus 1
  std::unique_ptr<const ElementOperator> _element;
  std::unique_ptr<Eigen::VectorXd> _inverseDiagonal;
  std::vector<double> _storedDisplacement; // scratch space of Apply
  Timer _timer;
};

template <class Grid, class Traversal>
ElasticityOperator<Grid, Traversal>::ElasticityOperator(Grid &grid, bool denseElement)
    : _grid(grid), _traversal(grid), _storedDisplacement(grid.boundary().fixed.size()),
      _timer(MPI_COMM_WORLD) {
  double material[2] = {1, grid.geometry().poissonRatio};
  double coordinates[24];
  setcoord(grid.geometry().voxelSize, coordinates);
  Stiffness_Matrix(material, 2, 8, 24, 3, 8, 6, coordinates, _stiffness.data());
  if (!denseElement)
    _element = std::make_unique<const ElementOperator>(_stiffness);
}

template <class Grid, class Traversal>
int ElasticityOperator<Grid, Traversal>::Apply(Eigen::VectorXd &x, Eigen::VectorXd &y) {
  // Identity on the fixed degrees of freedom, which do not act on the others.
  const std::vector<t_index> &fixed = _grid.boundary().fixed.dof;
  for (size_t i = 0; i < fixed.size(); ++i) {
    _storedDisplacement[i] = x[fixed[i]];
    x[fixed[i]] = 0;
  }
  ApplyUnconstrained(x, y);
  for (size_t i = 0; i < fixed.size(); ++i)
    x[fixed[i]] = y[fixed[i]] = _storedDisplacement[i];
  return 0;
}

template <class Grid, class Traversal>
void ElasticityOperator<Grid, Traversal>::ApplyUnconstrained(Eigen::VectorXd &x,
                                                             Eigen::VectorXd &y) {
  _timer.Restart("Apply");
  auto &&halo = _grid.halo();
  halo.startImport(x);
  y.setZero(_grid.nrDofs());
  halo.finishImport();
  halo.startExport();

  if (_element)
    _traversal.apply(x, y, [&](t_index, double w, const double *in, double *out) {
      _element->Apply(in, out);
      return w;
    });
  else
    _traversal.apply(x, y, [&](t_index, double w, const double *in, double *out) {
      Eigen::Map<ElementVector>(out).noalias() = _stiffness * Eigen::Map<const ElementVector>(in);
      return w;
    });

  halo.finishExport(y);
  _timer.Stop("Apply");
}

template <class Grid, class Traversal>
Eigen::VectorXd &ElasticityOperator<Grid, Traversal>::Diagonal() {
  if (!_inverseDiagonal) {
    auto diagonal = std::make_unique<Eigen::VectorXd>();
    diagonal->setZero(_grid.nrDofs());
    auto &&halo = _grid.halo();
    halo.startExport();
    _traversal.scatter(*diagonal, [&](t_index, double w, double *out) {
      Eigen::Map<ElementVector> values(out);
      values = _stiffness.diagonal();
      return w;
    });
    halo.finishExport(*diagonal);

    for (t_index dof : _grid.boundary().fixed.dof)
      (*diagonal)[dof] = 1;
    // Nodes without elements have a zero diagonal and stay zero.
    for (t_index i = 0; i < 3 * _grid.nrOwned(); ++i) {
      double &d = (*diagonal)[i];
      d = d == 0 ? 0 : 1 / d;
    }
    // Only now, as the import may overwrite the ghosts at once.
    halo.startImport(*diagonal);
    halo.finishImport();
    _inverseDiagonal = std::move(diagonal);
  }
  return *_inverseDiagonal;
}

template <class Grid, class Traversal>
void ElasticityOperator<Grid, Traversal>::SetVectorRandom(Eigen::VectorXd &x) {
  // A fixed hash of the node key and the direction gives the same vector on
  // every call, independent of the partition. Ghosts get the owner's values.
  x.resize(_grid.nrDofs());
  const std::vector<Node> &nodes = _grid.nodes();
  for (size_t i = 0; i < nodes.size(); ++i)
    for (unsigned c = 0; c < 3; ++c) {
      std::uint64_t v = std::uint64_t(nodes[i].key) + 0x9e3779b97f4a7c15ULL * (c + 1);
      v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
      v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
      v ^= v >> 31;
      x[3 * i + c] = 2.0 * double(v >> 11) * 0x1.0p-53 - 1.0;
    }
}

#endif
