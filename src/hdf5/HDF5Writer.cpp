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

#include "HDF5Writer.h"
#include "Communicator.h"
#include "HDF5Access.h"

#include <stdexcept>

HDF5Writer::HDF5Writer(const std::string &name)
    : _name(name), _access(new HDF5Access(name, H5F_ACC_RDWR)) {
  if (!_access->opened())
    throw std::runtime_error("Cannot open " + name + " for writing");
}

HDF5Writer::~HDF5Writer() = default;

void HDF5Writer::check(bool good, const std::string &path) const {
  Communicator().onEach([&] {
    if (!good)
      throw std::runtime_error("Cannot write " + path + " to " + _name);
  });
}

hid_t HDF5Writer::openDataset(const std::string &path, hid_t type, hid_t space) {
  const hid_t dataset = H5Dopen(_access->file(), path.c_str(), H5P_DEFAULT);
  if (dataset >= 0) {
    const HDF5Handle storedType(H5Dget_type(dataset), H5Tclose);
    const HDF5Handle storedSpace(H5Dget_space(dataset), H5Sclose);
    if (H5Tget_class(storedType) == H5Tget_class(type) && H5Tget_size(storedType) == H5Tget_size(type)
        && H5Sextent_equal(storedSpace, space) > 0)
      return dataset;
    // Results of another mesh or an older version
    H5Dclose(dataset);
    H5Ldelete(_access->file(), path.c_str(), H5P_DEFAULT);
  }
  const HDF5Handle link(H5Pcreate(H5P_LINK_CREATE), H5Pclose);
  H5Pset_create_intermediate_group(link, 1);
  return H5Dcreate(_access->file(), path.c_str(), type, space, link, H5P_DEFAULT, H5P_DEFAULT);
}

void HDF5Writer::writeTable(const std::string &path, hid_t type, const void *values,
                            const Rows &rows, int columns) {
  const hsize_t size[2] = {hsize_t(rows.total), hsize_t(columns)};
  const hsize_t offset[2] = {hsize_t(rows.offset), 0};
  const hsize_t count[2] = {hsize_t(rows.count), hsize_t(columns)};
  const HDF5Handle space(H5Screate_simple(2, size, nullptr), H5Sclose);
  const HDF5Handle memory(H5Screate_simple(2, count, nullptr), H5Sclose);
  const HDF5Handle dataset(openDataset(path, type, space), H5Dclose);
  const herr_t selected =
      rows.count > 0 ? H5Sselect_hyperslab(space, H5S_SELECT_SET, offset, nullptr, count, nullptr)
                     : H5Sselect_none(space);
  check(dataset >= 0 && selected >= 0, path);
  check(H5Dwrite(dataset, type, memory, space, _access->transfer(), values) >= 0, path);
}

void HDF5Writer::writeNumber(const std::string &path, hid_t type, const void *value) {
  const HDF5Handle space(H5Screate(H5S_SCALAR), H5Sclose);
  const HDF5Handle dataset(openDataset(path, type, space), H5Dclose);
  check(dataset >= 0, path);
  check(H5Dwrite(dataset, type, H5S_ALL, H5S_ALL, _access->transfer(), value) >= 0, path);
}
