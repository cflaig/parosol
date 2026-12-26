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

#ifndef PAROSOL_CLASSIC_WRITER_H
#define PAROSOL_CLASSIC_WRITER_H

#include "ElementResults.h"
#include "GlobalNodeIds.h"
#include "HDF5Writer.h"
#include "ResultWriter.h"
#include <Eigen/Core>
#include <string>
#include <vector>

//! Writes mesh and solution in the classic format (the layout of ParFE), see doc/file_format.md.
//! The destructor closes the file.
template <class Grid, class Traversal> class ClassicWriter : public ResultWriter {
public:
  ClassicWriter(const std::string &filename, Grid &grid, const Traversal &traversal)
      : _file(filename), _grid(grid), _traversal(traversal) {}

  void WriteMesh() override {
    WriteCoordinates();
    WriteElements();
    WriteMaterials();
  }

  void Write(const Frame &frame) override {
    WriteSolution(*frame.displacement);
    Nodal("/Solution/Nodal forces", frame.forces().data(), 3);
  }

private:
  void WriteSolution(Eigen::VectorXd &displacement) {
    Nodal("/Solution/Nodal displacements", displacement.data(), 3);
    const ElementResults results = computeElementResults(_grid, _traversal, displacement);
    Element("/Solution/VonMises", results.vonMises.data(), 1);
    Element("/Solution/SED", results.energyDensity.data(), 1);
    Element("/Solution/EFF", results.effectiveStrain.data(), 1);
    Element("/Solution/Element stress", results.stress.data(), 6);
    Element("/Solution/Element strain", results.strain.data(), 6);
  }

  template <class T> void Nodal(const std::string &name, const T *values, int perNode) {
    _file.write(name, values, {_grid.nrOwnedGlobal(), _grid.nodeOffset(), long(_grid.nrOwned())}, perNode);
  }
  template <class T> void Element(const std::string &name, const T *values, int perElement) {
    _file.write(name, values, {_grid.nrElementsGlobal(), _grid.elementOffset(), long(_grid.nrElements())},
                perElement);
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
    Nodal("/Mesh/Coordinates", coordinates.data(), 3);
  }

  void WriteElements() {
    const Eigen::VectorXd ids = globalNodeIds(_grid);
    std::vector<int> corners(8 * size_t(_grid.nrElements()));
    _traversal.connectivity([&](t_index element, const t_index *corner) {
      for (int k = 0; k < 8; ++k)
        corners[8 * size_t(element) + k] = int(ids[3 * corner[k]]);
    });
    Element("/Mesh/Elements", corners.data(), 8);
  }

  void WriteMaterials() {
    std::vector<float> moduli(_grid.nrElements());
    _grid.forEachElement([&](t_index element, t_index, double w) { 
      moduli[element] = float(_grid.geometry().modulus(w));
    });
    Element("/Mesh/Material IDs", moduli.data(), 1);
  }

  HDF5Writer _file;
  Grid &_grid;
  const Traversal &_traversal;
};

#endif
