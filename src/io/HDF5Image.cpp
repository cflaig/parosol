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

#include "HDF5Image.h"
#include "Config.h"
#include "Timing.h"

#include <hdf5.h>
#include <iostream>
#include <map>
#include <mpi.h>
#include <stdexcept>
#include <tuple>

std::vector<NodalValue>
HDF5Image::ReadNodalValues(HDF5_GReader &reader, const std::string &name) const {
  hsize_t size[3];
  if (reader.GetSizeOfDataset((name + "_Values").c_str(), size, 1) <= 0)
    return {};

  // Every rank reads an equal share of the rows.
  const int rank = _layout.PID(), ranks = _layout.PSIZE();
  const double share = double(size[0]) / ranks;
  hsize_t offset = rank * share;
  const hsize_t end = rank == ranks - 1 ? size[0] : hsize_t((rank + 1) * share);
  hsize_t count = end - offset;

  std::vector<float> values(count);
  std::vector<short> rows(4 * count); // z, y, x, direction
  reader.Read((name + "_Values").c_str(), values.data(), &offset, &count, 1);
  reader.Read((name + "_Coordinates").c_str(), rows.data(), size[0], count, 4, offset);

  // Sorted by position; the last value wins if a row occurs twice.
  std::map<std::tuple<short, short, short, short>, float> unique;
  for (hsize_t i = 0; i < count; ++i) {
    const short *row = &rows[4 * i];
    double value = values[i];
    if (value == 0)
      value = 1e-16;
    unique[{row[0], row[1], row[2], row[3]}] = value;
  }
  std::vector<NodalValue> result;
  result.reserve(unique.size());
  for (const auto &[position, value] : unique) {
    const auto [z, y, x, direction] = position;
    // Coordinates are unsigned 16 bit in the file.
    result.push_back({static_cast<unsigned short>(x), static_cast<unsigned short>(y),
                      static_cast<unsigned short>(z), direction, value});
  }
  return result;
}

ImageModel HDF5Image::Read() {
  Timer timer(MPI_COMM_WORLD);
  t_timing elapsed_time;
  const int MyPID = _layout.PID();
  const long *cpuGrid = _layout.CPUGrid(), *cpuCoord = _layout.CPUCoord();
  PCOUT(MyPID, " Reading the image, ranks in x: " << cpuGrid[0] << " in y: " << cpuGrid[1]
                   << " in z: " << cpuGrid[2] << "\n")

  ImageModel model;
  GridGeometry &geometry = model.geometry;

  HDF5_GReader reader(_file);
  if (!reader.Select("Image_Data"))
    throw std::runtime_error("Cannot open the group /Image_Data in " + _file);

  // The file is stored in (z, y, x) order.
  hsize_t size[3];
  reader.GetSizeOfDataset("Image", size, 3);
  hsize_t offset[3], count[3];
  for (int i = 0; i < 3; i++) {
    const hsize_t voxels = size[2 - i];
    const double share = double(voxels) / cpuGrid[i];
    const hsize_t begin = cpuCoord[i] * share;
    const hsize_t end =
        cpuCoord[i] == cpuGrid[i] - 1 ? voxels : hsize_t((cpuCoord[i] + 1) * share);
    offset[2 - i] = begin;
    count[2 - i] = end - begin;
    geometry.global[i] = voxels;
    geometry.corner[i] = begin;
    geometry.local[i] = end - begin;
  }

  {
    std::vector<float> image(count[0] * count[1] * count[2]);
    timer.Start("Image");
    reader.Read("Image", image.data(), offset, count, 3);
    timer.Stop("Image");
    elapsed_time = timer.ElapsedTime("Image");
    PCOUT(MyPID, "Time for Reading the Image: " << COUTTIME(elapsed_time) << "s\n");
    model.modulus.assign(image.begin(), image.end());
  }

  timer.Start("BC");
  model.fixed = ReadNodalValues(reader, "Fixed_Displacement");
  model.loaded = ReadNodalValues(reader, "Loaded_Nodes");
  timer.Stop("BC");
  elapsed_time = timer.ElapsedTime("BC");
  PCOUT(MyPID, "Time for Reading BC: " << COUTTIME(elapsed_time) << "s\n");

  double voxelSize;
  reader.Read("Voxelsize", H5T_NATIVE_DOUBLE, &voxelSize);
  for (double &h : geometry.voxelSize)
    h = voxelSize;
  reader.Read("Poisons_ratio", H5T_NATIVE_DOUBLE, &geometry.poissonRatio);

  PCOUT(MyPID, "\nHDF5 ImageReader: \n")
  PCOUT(MyPID, "  global Dimension: " << geometry.global[0] << " " << geometry.global[1] << " "
                   << geometry.global[2] << "\n")
  PCOUT(MyPID, "  local Dimension: " << geometry.local[0] << " " << geometry.local[1] << " "
                   << geometry.local[2] << " Resolution: " << voxelSize << "\n")
  PCOUT(MyPID, "  Poison's ratio: " << geometry.poissonRatio << "\n")

  long local[2] = {long(model.fixed.size()), long(model.loaded.size())}, global[2];
  MPI_Reduce(local, global, 2, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
  PCOUT(MyPID, "  BC: Fixednodesize: " << global[0] << " loadednodesize " << global[1] << "\n")
  return model;
}
