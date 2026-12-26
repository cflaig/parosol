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
#include "MaterialElement.h"
#include "StiffnessMatrix.h"
#include "Threads.h"
#include "Timing.h"

#include <Eigen/Core>
#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>

/*! Matrix-free global stiffness matrix.
 *
 * All elements have the same shape and differ in the material only, see
 * MaterialElement. The traversal moves the values between nodal vectors and
 * elements.
 */
template <class Grid, class Traversal> class ElasticityOperator : public StiffnessMatrix {
public:
  //! denseElement: multiply by the dense 24x24 element matrix instead of
  //! using its symmetries (reference and benchmarking).
  explicit ElasticityOperator(Grid &grid, bool denseElement = false)
      : _grid(grid), _traversal(grid), _dense(denseElement),
        _element(makeMaterialElement(grid.geometry(), denseElement)),
        _storedDisplacement(grid.boundary().fixed.size()) {}

  int Apply(Eigen::VectorXd &x, Eigen::VectorXd &y) override;
  void ApplyUnconstrained(Eigen::VectorXd &x, Eigen::VectorXd &y) override;
  Eigen::VectorXd &Diagonal() override;
  //! To be called after the material of elements has changed. References to
  //! the diagonal stay valid.
  void MaterialChanged() {
    if (_inverseDiagonal)
      computeInverseDiagonal(*_inverseDiagonal);
  }

  const std::string Label() const override { return "Matrix"; }
  t_index GetNrDofs() override { return _grid.nrDofs(); }
  double dot(Eigen::VectorXd &a, Eigen::VectorXd &b) override { return _grid.halo().dot(a, b); }
  void SetVectorRandom(Eigen::VectorXd &x) override;

  Grid &grid() { return _grid; }
  const Traversal &traversal() const { return _traversal; }
  bool UsesDenseElement() const { return _dense; }

  //! Time of all products, including the exchange with other ranks.
  double applySeconds() const { return _applyTime.seconds(); }

  friend std::ostream &operator<<(std::ostream &stream, const ElasticityOperator &op) {
    const GridGeometry &g = op._grid.geometry();
    std::ostringstream poisson;
    if (g.material == MaterialForm::Modulus)
      poisson << "E: 1 Poisson: " << g.poissonRatio;
    else
      poisson << "E and Poisson of each element";
    return stream << "Matrix:\n   used Grid Size: " << g.global[0] << ", " << g.global[1] << ", "
                  << g.global[2] << "\n   used Grid Resolution: " << g.voxelSize[0] << ", "
                  << g.voxelSize[1] << ", " << g.voxelSize[2]
                  << "\n   used Material properties:   " << poisson.str()
                  << "\n   used element product: " << (op._dense ? "dense" : "symmetric")
                  << std::endl;
  }

private:
  void computeInverseDiagonal(Eigen::VectorXd &diagonal);

  Grid &_grid;
  Traversal _traversal;
  const bool _dense;
  const MaterialElement _element;
  std::unique_ptr<Eigen::VectorXd> _inverseDiagonal;
  std::vector<double> _storedDisplacement; // scratch space of Apply
  Stopwatch _applyTime;
};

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
  _applyTime.start();
  auto &&halo = _grid.halo();
  halo.startImport(x);
  threads::setZero(y, _grid.nrDofs());
  halo.finishImport();
  halo.startExport();

  std::visit([&](const auto &element) {
    _traversal.apply(x, y, [&](t_index, double w, const double *in, double *out) {
      return element.Apply(w, in, out);
    });
  }, _element);

  halo.finishExport(y);
  _applyTime.stop();
}

template <class Grid, class Traversal>
Eigen::VectorXd &ElasticityOperator<Grid, Traversal>::Diagonal() {
  if (!_inverseDiagonal) {
    _inverseDiagonal = std::make_unique<Eigen::VectorXd>();
    computeInverseDiagonal(*_inverseDiagonal);
  }
  return *_inverseDiagonal;
}

template <class Grid, class Traversal>
void ElasticityOperator<Grid, Traversal>::computeInverseDiagonal(Eigen::VectorXd &diagonal) {
  threads::setZero(diagonal, _grid.nrDofs());
  auto &&halo = _grid.halo();
  halo.startExport();
  std::visit([&](const auto &element) {
    _traversal.scatter(diagonal, [&](t_index, double w, double *out) {
      std::fill(out, out + 24, 1.0);
      return element.Diagonal(w);
    });
  }, _element);
  halo.finishExport(diagonal);

  for (t_index dof : _grid.boundary().fixed.dof)
    diagonal[dof] = 1;
  // Nodes without elements have a zero diagonal and stay zero.
  threads::inRanges(3 * size_t(_grid.nrOwned()), [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      double &d = diagonal[Eigen::Index(i)];
      d = d == 0 ? 0 : 1 / d;
    }
  });
  // Only now, as the import may overwrite the ghosts at once.
  halo.startImport(diagonal);
  halo.finishImport();
}

template <class Grid, class Traversal>
void ElasticityOperator<Grid, Traversal>::SetVectorRandom(Eigen::VectorXd &x) {
  // A fixed hash of the node key and the direction gives the same vector on
  // every call, independent of the partition. Ghosts get the owner's values.
  x.resize(_grid.nrDofs());
  const std::vector<Node> &nodes = _grid.nodes();
  threads::inRanges(nodes.size(), [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i)
      for (unsigned c = 0; c < 3; ++c) {
        std::uint64_t v = std::uint64_t(nodes[i].key) + 0x9e3779b97f4a7c15ULL * (c + 1);
        v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
        v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
        v ^= v >> 31;
        x[3 * i + c] = 2.0 * double(v >> 11) * 0x1.0p-53 - 1.0;
      }
  });
}

#endif
