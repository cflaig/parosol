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

#ifndef PAROSOL_PARFE_WRITER_H
#define PAROSOL_PARFE_WRITER_H

#include "ElementResults.h"
#include "GWriter.hpp"
#include "GlobalNodeIds.h"
#include <Eigen/Core>
#include <string>
#include <vector>

//! Writes mesh and solution in the layout of ParFE, see doc/file_format.md.
//! The destructor closes the file.
template <class Grid, class Traversal> class ParfeWriter {
public:
  ParfeWriter(const std::string &filename, Grid &grid, const Traversal &traversal)
      : _writer(filename, MPI_COMM_WORLD), _grid(grid), _traversal(traversal) {}

  void WriteMesh() {
    _writer.Select("/Mesh");
    WriteCoordinates();
    WriteElements();
    WriteMaterials();
  }

  //! Displacements, stresses and strains. Updates the ghosts of displacement.
  void WriteSolution(Eigen::VectorXd &displacement) {
    _writer.Select("/Solution");
    Nodal("Nodal displacements", displacement.data(), 3);
    const ElementResults results = computeElementResults(_grid, _traversal, displacement);
    Element("VonMises", results.vonMises.data(), 1);
    Element("SED", results.energyDensity.data(), 1);
    Element("EFF", results.effectiveStrain.data(), 1);
    Element("Element stress", results.stress.data(), 6);
    Element("Element strain", results.strain.data(), 6);
  }

  void WriteForces(const Eigen::VectorXd &force) {
    _writer.Select("/Solution");
    Nodal("Nodal forces", force.data(), 3);
  }

private:
  // The HDF5 wrapper takes the buffer as non-const but only reads it.
  template <class T> void Nodal(const std::string &name, const T *values, int perNode) {
    _writer.Write(name, const_cast<T *>(values), _grid.nrOwnedGlobal(), _grid.nrOwned(), perNode,
                  _grid.nodeOffset());
  }
  template <class T> void Element(const std::string &name, const T *values, int perElement) {
    _writer.Write(name, const_cast<T *>(values), _grid.nrElementsGlobal(), _grid.nrElements(),
                  perElement, _grid.elementOffset());
  }

  void WriteCoordinates() {
    const double *size = _grid.geometry().voxelSize;
    std::vector<double> coordinates;
    coordinates.reserve(3 * size_t(_grid.nrOwned()));
    for (t_index i = 0; i < _grid.nrOwned(); ++i) {
      const auto p = Grid::Curve::decode(_grid.nodes()[i].key);
      for (int c = 0; c < 3; ++c)
        coordinates.push_back(p[c] * size[c]);
    }
    Nodal("Coordinates", coordinates.data(), 3);
  }

  void WriteElements() {
    const Eigen::VectorXd ids = globalNodeIds(_grid);
    std::vector<int> corners(8 * size_t(_grid.nrElements()));
    _traversal.connectivity([&](t_index element, const t_index *corner) {
      for (int k = 0; k < 8; ++k)
        corners[8 * size_t(element) + k] = int(ids[3 * corner[k]]);
    });
    Element("Elements", corners.data(), 8);
  }

  void WriteMaterials() {
    // TODO the format wants floating point numbers, but this truncates them
    std::vector<int> moduli(_grid.nrElements());
    _grid.forEachElement([&](t_index element, t_index, double w) { moduli[element] = int(w); });
    Element("Material IDs", moduli.data(), 1);
  }

  HDF5_GWriter _writer;
  Grid &_grid;
  const Traversal &_traversal;
};

#endif
