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
#include "Threads.h"
#include "Timing.h"
#include "Toolbox.h"
#include "fem.h"

#include <Eigen/Core>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>

/*! Matrix-free global stiffness matrix.
 *
 * All elements have the same shape. With the same Poisson's ratio, one element
 * matrix, scaled by Young's modulus of each element, is enough. Otherwise two
 * matrices are combined with the Lame constants of each element. The
 * traversal moves the values between nodal vectors and elements.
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
  //! To be called after the material of elements has changed. References to
  //! the diagonal stay valid.
  void MaterialChanged() {
    if (_inverseDiagonal)
      computeInverseDiagonal(*_inverseDiagonal);
  }

  const std::string Label() const override { return "Matrix"; }
  t_index GetNrDofs() override { return _grid.nrDofs(); }
  double dot(Eigen::VectorXd &a, Eigen::VectorXd &b) override { return _grid.halo().dot(a, b); }
  int GetPID() override { return _grid.halo().rank(); }
  void SetVectorRandom(Eigen::VectorXd &x) override;

  Grid &grid() { return _grid; }
  const Traversal &traversal() const { return _traversal; }
  bool UsesDenseElement() const { return _dense; }

  void PrintTimings() {
    t_timing ela = _timer.ElapsedTime("Apply");
    PCOUT(GetPID(), "Applytime " << COUTTIME(ela) << std::endl)
  }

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
  static ElementMatrix elementMatrix(const Grid &grid, double modulus, double poissonRatio);
  // The coarse operators need the same choice, so it is made at run time.
  void computeInverseDiagonal(Eigen::VectorXd &diagonal);
  bool sameRatio() const { return _grid.geometry().material == MaterialForm::Modulus; }

  Grid &_grid;
  Traversal _traversal;
  bool _dense;
  ElementMatrix _stiffness; // for Young's modulus 1 and the common Poisson's ratio
  ElementMatrix _unitLambda, _unitMu; // for (lambda, mu) = (1, 0) and (0, 1)
  const ElementOperator _element;
  const LameElementOperator _lameElement;
  std::unique_ptr<Eigen::VectorXd> _inverseDiagonal;
  std::vector<double> _storedDisplacement; // scratch space of Apply
  Timer _timer;
};

template <class Grid, class Traversal>
typename ElasticityOperator<Grid, Traversal>::ElementMatrix
ElasticityOperator<Grid, Traversal>::elementMatrix(const Grid &grid, double modulus,
                                                   double poissonRatio) {
  const double material[2] = {modulus, poissonRatio};
  double coordinates[24];
  setcoord(grid.geometry().voxelSize, coordinates);
  ElementMatrix K;
  Stiffness_Matrix(material, 2, 8, 24, 3, 8, 6, coordinates, K.data());
  return K;
}

template <class Grid, class Traversal>
ElasticityOperator<Grid, Traversal>::ElasticityOperator(Grid &grid, bool denseElement)
    : _grid(grid), _traversal(grid), _dense(denseElement),
      _stiffness(elementMatrix(grid, 1, grid.geometry().poissonRatio)),
      _unitLambda(elementMatrix(grid, 2.5, 0.25) - elementMatrix(grid, 2, 0)),
      _unitMu(elementMatrix(grid, 2, 0)), _element(_stiffness), _lameElement(_unitLambda, _unitMu),
      _storedDisplacement(grid.boundary().fixed.size()), _timer(MPI_COMM_WORLD) {}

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
  threads::setZero(y, _grid.nrDofs());
  halo.finishImport();
  halo.startExport();

  using Output = Eigen::Map<ElementVector>;
  using Input = Eigen::Map<const ElementVector>;
  if (sameRatio() && !_dense)
    _traversal.apply(x, y, [&](t_index, double w, const double *in, double *out) {
      _element.Apply(in, out);
      return w;
    });
  else if (sameRatio())
    _traversal.apply(x, y, [&](t_index, double w, const double *in, double *out) {
      Output(out).noalias() = _stiffness * Input(in);
      return w;
    });
  else if (!_dense)
    _traversal.apply(x, y, [&](t_index, double w, const double *in, double *out) {
      _lameElement.Apply(unpack(w), in, out);
      return 1.0;
    });
  else
    _traversal.apply(x, y, [&](t_index, double w, const double *in, double *out) {
      const Lame m = unpack(w);
      Output(out).noalias() = m.lambda * (_unitLambda * Input(in));
      Output(out).noalias() += m.mu * (_unitMu * Input(in));
      return 1.0;
    });

  halo.finishExport(y);
  _timer.Stop("Apply");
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
  _traversal.scatter(diagonal, [&](t_index, double w, double *out) {
    Eigen::Map<ElementVector> values(out);
    if (sameRatio()) {
      values = _stiffness.diagonal();
      return w;
    }
    const Lame m = unpack(w);
    values = m.lambda * _unitLambda.diagonal() + m.mu * _unitMu.diagonal();
    return 1.0;
  });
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
