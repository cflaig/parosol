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

#include "ClassicReader.h"
#include "Config.h"
#include "ImageParts.h"
#include "Timing.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <mpi.h>

namespace {

const std::string group = "/Image_Data";
const char *const ratioRange = "must be greater than -1 and less than 0.5";

//! Factor from the unit in an attribute of /Image_Data to the standard unit,
//! the first one in units. 1 if the file does not name a unit.
double unitFactor(const HDF5Reader &file, const std::string &attribute, const char *standard,
                  const std::map<std::string, double> &units) {
  const std::string unit = file.attribute(group, attribute, standard);
  const auto it = units.find(unit);
  if (it == units.end()) {
    std::string known;
    for (const auto &u : units)
      known += " " + u.first;
    file.fail(group, attribute + " is '" + unit + "', known are:" + known);
  }
  return it->second;
}

} // namespace

void ClassicReader::ReadImage(ImageModel &model) const {
  const std::string path = group + "/Image";
  setImageSize(_file, path, _layout, model.geometry);
  const ImageBlock block(model.geometry);
  const std::vector<float> image = _file.read<float>(path, block.offset, block.count);
  model.material.assign(image.begin(), image.end());
}

std::vector<NodalValue> ClassicReader::ReadNodalValues(const std::string &name,
                                                   const t_coord *voxels) const {
  const std::string valuePath = group + "/" + name + "_Values",
                    rowPath = group + "/" + name + "_Coordinates";
  if (!_file.has(valuePath) && !_file.has(rowPath))
    return {};
  const HDF5Reader::Shape size = _file.shape(valuePath), rowSize = _file.shape(rowPath);
  const HDF5Reader::Size n = HDF5Reader::product(size);
  if (size.empty() || n != size[0])
    _file.fail(valuePath, "must have one value per row");
  if (rowSize.size() != 2 || rowSize[1] != 4 || rowSize[0] != n)
    _file.fail(rowPath, "must have four columns (z, y, x, direction) and one row per value");

  // Every rank reads an equal share of the rows.
  HDF5Reader::Shape offset(size.size(), 0), count(size.size(), 1);
  share(n, _layout.PID(), _layout.PSIZE(), offset[0], count[0]);
  const std::vector<float> values = _file.read<float>(valuePath, offset, count);
  const std::vector<unsigned short> rows =
      _file.read<unsigned short>(rowPath, {offset[0], 0}, {count[0], 4});

  std::vector<NodalValue> result;
  result.reserve(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    const unsigned short *row = &rows[4 * i];
    if (row[0] > voxels[2] || row[1] > voxels[1] || row[2] > voxels[0] || row[3] > 2)
      _file.fail(rowPath, "row " + std::to_string(offset[0] + i) + " is not a node of the image");
    if (!std::isfinite(values[i]))
      _file.fail(valuePath, "row " + std::to_string(offset[0] + i) + " is not a finite number");
    result.push_back({row[2], row[1], row[0], short(row[3]), values[i] == 0 ? 1e-16f : values[i]});
  }
  return result;
}

double ClassicReader::ReadPoissonRatio() const {
  const std::string path = group + "/Poisons_ratio";
  const std::vector<double> ratio = _file.readAll<double>(path);
  if (ratio.size() != 1)
    _file.fail(path, "must have one value");
  if (!(ratio[0] > -1 && ratio[0] < 0.5))
    _file.fail(path, ratioRange);
  return ratio[0];
}

void ClassicReader::ReadPoissonImage(ImageModel &model) const {
  const std::string path = group + "/Poissons_ratio_Image";
  GridGeometry &g = model.geometry;
  if (_file.shape(path) != HDF5Reader::Shape{g.global[2], g.global[1], g.global[0]})
    _file.fail(path, "must have the size of Image");
  const ImageBlock block(g);
  const std::vector<float> ratio = _file.read<float>(path, block.offset, block.count);

  double range[2] = {1, 1}; // smallest ratio, negative largest ratio
  for (size_t i = 0; i < ratio.size(); ++i)
    if (model.material[i] > 0) {
      if (!(ratio[i] > -1 && ratio[i] < 0.5f))
        _file.fail(path, ratioRange);
      range[0] = std::min<double>(range[0], ratio[i]);
      range[1] = std::min<double>(range[1], -ratio[i]);
    }
  MPI_Allreduce(MPI_IN_PLACE, range, 2, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  g.poissonRatio = range[0];
  if (range[0] == -range[1])
    return;

  g.material = MaterialForm::Lame;
  for (size_t i = 0; i < ratio.size(); ++i)
    if (model.material[i] > 0)
      model.material[i] = pack(Lame::of(model.material[i], ratio[i]));
}

ImageModel ClassicReader::Read() {
  Timer timer(MPI_COMM_WORLD);
  t_timing elapsed_time;
  const int MyPID = _layout.PID();
  const long *cpuGrid = _layout.CPUGrid();
  PCOUT(MyPID, " Reading the image, ranks in x: " << cpuGrid[0] << " in y: " << cpuGrid[1]
                   << " in z: " << cpuGrid[2] << "\n")

  if (!_file.has(group))
    _file.fail(group, "group is missing");
  const long fileVersion = _file.attribute(group, "format_version", 1);
  if (fileVersion < 1 || fileVersion > version)
    _file.fail(group, "format_version is " + std::to_string(fileVersion) +
                          ", this ParOSol reads up to " + std::to_string(version));
  const double length = unitFactor(_file, "length_unit", "mm", {{"mm", 1}, {"um", 1e-3}, {"m", 1e3}});
  const double stress =
      unitFactor(_file, "stress_unit", "MPa", {{"MPa", 1}, {"GPa", 1e3}, {"Pa", 1e-6}});

  ImageModel model;
  GridGeometry &geometry = model.geometry;
  timer.Start("Image");
  ReadImage(model);
  timer.Stop("Image");
  elapsed_time = timer.ElapsedTime("Image");
  PCOUT(MyPID, "Time for Reading the Image: " << COUTTIME(elapsed_time) << "s\n");

  timer.Start("BC");
  model.fixed = ReadNodalValues("Fixed_Displacement", geometry.global);
  model.loaded = ReadNodalValues("Loaded_Nodes", geometry.global);
  timer.Stop("BC");
  elapsed_time = timer.ElapsedTime("BC");
  PCOUT(MyPID, "Time for Reading BC: " << COUTTIME(elapsed_time) << "s\n");

  const double voxelSize = readVoxelSize(_file, group + "/Voxelsize") * length;
  for (double &h : geometry.voxelSize)
    h = voxelSize;
  if (stress != 1)
    for (double &e : model.material)
      e *= stress;
  if (_file.has(group + "/Poissons_ratio_Image"))
    ReadPoissonImage(model);
  else
    geometry.poissonRatio = ReadPoissonRatio();
  if (length != 1)
    for (NodalValue &v : model.fixed)
      v.value = float(v.value * length);

  PCOUT(MyPID, "\nHDF5 ImageReader: \n")
  PCOUT(MyPID, "  global Dimension: " << geometry.global[0] << " " << geometry.global[1] << " "
                   << geometry.global[2] << "\n")
  PCOUT(MyPID, "  local Dimension: " << geometry.local[0] << " " << geometry.local[1] << " "
                   << geometry.local[2] << " Resolution: " << voxelSize << "\n")
  if (geometry.material == MaterialForm::Modulus)
    PCOUT(MyPID, "  Poisson's ratio: " << geometry.poissonRatio << "\n")
  else
    PCOUT(MyPID, "  Poisson's ratio: different for the voxels\n")

  long local[2] = {long(model.fixed.size()), long(model.loaded.size())}, global[2];
  MPI_Reduce(local, global, 2, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
  PCOUT(MyPID, "  BC: Fixednodesize: " << global[0] << " loadednodesize " << global[1] << "\n")
  return model;
}
