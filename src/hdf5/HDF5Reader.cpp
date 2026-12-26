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

#include "HDF5Reader.h"
#include "HDF5Handle.h"

#include <mpi.h>
#include <stdexcept>

HDF5Reader::HDF5Reader(const std::string &name) : _name(name) {
  // Errors are reported by exceptions.
  H5Eset_auto(H5E_DEFAULT, nullptr, nullptr);
  const HDF5Handle access(H5Pcreate(H5P_FILE_ACCESS), H5Pclose);
  H5Pset_fapl_mpio(access, MPI_COMM_WORLD, MPI_INFO_NULL);
  _file = H5Fopen(name.c_str(), H5F_ACC_RDONLY, access);
  if (_file < 0)
    throw std::runtime_error("Cannot open " + name + " as an HDF5 file");
  _transfer = H5Pcreate(H5P_DATASET_XFER);
  H5Pset_dxpl_mpio(_transfer, H5FD_MPIO_COLLECTIVE);
}

HDF5Reader::~HDF5Reader() {
  H5Pclose(_transfer);
  H5Fclose(_file);
}

void HDF5Reader::fail(const std::string &path, const std::string &message) const {
  throw std::runtime_error(_name + ": " + path + ": " + message);
}

bool HDF5Reader::has(const std::string &path) const {
  const HDF5Handle object(H5Oopen(_file, path.c_str(), H5P_DEFAULT), H5Oclose);
  return object >= 0;
}

HDF5Reader::Shape HDF5Reader::shape(const std::string &path) const {
  const HDF5Handle dataset(H5Dopen(_file, path.c_str(), H5P_DEFAULT), H5Dclose);
  if (dataset < 0)
    fail(path, "dataset is missing");
  const HDF5Handle space(H5Dget_space(dataset), H5Sclose);
  const int dimensions = H5Sget_simple_extent_ndims(space);
  if (dimensions < 0)
    fail(path, "cannot read the size");
  Shape result(dimensions);
  H5Sget_simple_extent_dims(space, result.data(), nullptr);
  return result;
}

void HDF5Reader::readBlock(const std::string &path, hid_t type, const Shape &offset,
                          const Shape &count, void *values) const {
  const HDF5Handle dataset(H5Dopen(_file, path.c_str(), H5P_DEFAULT), H5Dclose);
  if (dataset < 0)
    fail(path, "dataset is missing");
  const HDF5Handle space(H5Dget_space(dataset), H5Sclose);
  const HDF5Handle memory(H5Screate_simple(int(count.size()), count.data(), nullptr), H5Sclose);
  if (count.empty() ? H5Sselect_all(space) < 0
                    : H5Sselect_hyperslab(space, H5S_SELECT_SET, offset.data(), nullptr,
                                          count.data(), nullptr) < 0)
    fail(path, "cannot select a part of the dataset");
  if (H5Dread(dataset, type, memory, space, _transfer, values) < 0)
    fail(path, "cannot read the numbers");
}

long HDF5Reader::attribute(const std::string &path, const std::string &name, long fallback) const {
  if (H5Aexists_by_name(_file, path.c_str(), name.c_str(), H5P_DEFAULT) <= 0)
    return fallback;
  const HDF5Handle attribute(
      H5Aopen_by_name(_file, path.c_str(), name.c_str(), H5P_DEFAULT, H5P_DEFAULT), H5Aclose);
  const HDF5Handle space(H5Aget_space(attribute), H5Sclose);
  long value;
  if (H5Sget_simple_extent_npoints(space) != 1 || H5Aread(attribute, H5T_NATIVE_LONG, &value) < 0)
    fail(path, "attribute " + name + " must be one integer");
  return value;
}

std::string HDF5Reader::attribute(const std::string &path, const std::string &name,
                                 const std::string &fallback) const {
  if (H5Aexists_by_name(_file, path.c_str(), name.c_str(), H5P_DEFAULT) <= 0)
    return fallback;
  const HDF5Handle attribute(
      H5Aopen_by_name(_file, path.c_str(), name.c_str(), H5P_DEFAULT, H5P_DEFAULT), H5Aclose);
  const HDF5Handle space(H5Aget_space(attribute), H5Sclose);
  const HDF5Handle stored(H5Aget_type(attribute), H5Tclose);
  if (H5Sget_simple_extent_npoints(space) != 1 || H5Tget_class(stored) != H5T_STRING)
    fail(path, "attribute " + name + " must be one string");

  std::string value;
  if (H5Tis_variable_str(stored) > 0) {
    char *text = nullptr;
    if (H5Aread(attribute, stored, &text) < 0 || text == nullptr)
      fail(path, "cannot read the attribute " + name);
    value = text;
    H5free_memory(text);
  } else {
    std::vector<char> text(H5Tget_size(stored) + 1, '\0');
    if (H5Aread(attribute, stored, text.data()) < 0)
      fail(path, "cannot read the attribute " + name);
    value = text.data();
  }
  return value.substr(0, value.find_last_not_of(' ') + 1);
}
