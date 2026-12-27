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
#include "ImageParts.h"
#include "Log.h"

#include <algorithm>
#include <cmath>
#include <map>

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
  setImageSize(_file, path, _ranks, model.geometry);
  const ImageBlock block(model.geometry);
  model.material = _file.read<float>(path, block.offset, block.count);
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
  share(n, _comm.rank(), _comm.size(), offset[0], count[0]);
  const std::vector<float> values = _file.read<float>(valuePath, offset, count);
  // Preserve negative and fractional indices until they have been checked.
  const auto rows = _file.read<double>(rowPath, {offset[0], 0}, {count[0], 4});
  auto validIndex = [](double value, t_coord last) {
    return value >= 0 && value <= last && std::trunc(value) == value;
  };

  std::vector<NodalValue> result;
  result.reserve(values.size());
  _comm.onEach([&] {
    for (size_t i = 0; i < values.size(); ++i) {
      const double *row = &rows[4 * i];
      if (!validIndex(row[0], voxels[2]) || !validIndex(row[1], voxels[1]) || !validIndex(row[2], voxels[0]))
        _file.fail(rowPath, "row " + std::to_string(offset[0] + i) + " is not a node of the image");
      if (!validIndex(row[3], 2))
        _file.fail(rowPath, "row " + std::to_string(offset[0] + i) + " has an invalid direction");
      if (!std::isfinite(values[i]))
        _file.fail(valuePath, "row " + std::to_string(offset[0] + i) + " is not a finite number");
      result.push_back({t_coord(row[2]), t_coord(row[1]), t_coord(row[0]), short(row[3]),
                        values[i] == 0 ? 1e-16f : values[i]});
    }
  });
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

  std::vector<double> material = toDouble(model.material);
  double range[2] = {1, 1}; // smallest ratio, negative largest ratio
  _comm.onEach([&] {
    for (size_t i = 0; i < ratio.size(); ++i)
      if (material[i] > 0) {
        if (!(ratio[i] > -1 && ratio[i] < 0.5f))
          _file.fail(path, ratioRange);
        range[0] = std::min<double>(range[0], ratio[i]);
        range[1] = std::min<double>(range[1], -ratio[i]);
      }
  });
  _comm.min(range, 2);
  g.poissonRatio = range[0];
  if (range[0] == -range[1])
    return;

  g.material = MaterialForm::Lame;
  for (size_t i = 0; i < ratio.size(); ++i)
    if (material[i] > 0)
      material[i] = pack(Lame::of(material[i], ratio[i]));
  model.material = std::move(material);
}

ImageModel ClassicReader::Read() {
  Log log;
  log << " Reading the image, ranks in x: " << _ranks.size(0) << " in y: " << _ranks.size(1)
      << " in z: " << _ranks.size(2) << "\n";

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
  log.timed("Time for Reading the Image", [&] { ReadImage(model); });
  log.timed("Time for Reading BC", [&] {
    model.fixed = ReadNodalValues("Fixed_Displacement", geometry.global);
    model.loaded = ReadNodalValues("Loaded_Nodes", geometry.global);
  });

  const double voxelSize = readVoxelSize(_file, group + "/Voxelsize") * length;
  for (double &h : geometry.voxelSize)
    h = voxelSize;
  if (stress != 1) {
    std::vector<double> material = toDouble(model.material);
    for (double &e : material)
      e *= stress;
    model.material = std::move(material);
  }
  if (_file.has(group + "/Poissons_ratio_Image"))
    ReadPoissonImage(model);
  else
    geometry.poissonRatio = ReadPoissonRatio();
  if (length != 1)
    for (NodalValue &v : model.fixed)
      v.value = float(v.value * length);

  long conditions[2] = {long(model.fixed.size()), long(model.loaded.size())};
  _comm.sum(conditions, 2);
  const t_coord *global = geometry.global, *local = geometry.local;
  log << "\nHDF5 ImageReader: \n"
      << "  global Dimension: " << global[0] << " " << global[1] << " " << global[2] << "\n"
      << "  local Dimension: " << local[0] << " " << local[1] << " " << local[2]
      << " Resolution: " << voxelSize << "\n  Poisson's ratio: ";
  if (geometry.material == MaterialForm::Modulus)
    log << geometry.poissonRatio << "\n";
  else
    log << "different for the voxels\n";
  log << "  BC: Fixednodesize: " << conditions[0] << " loadednodesize " << conditions[1] << "\n";
  return model;
}
