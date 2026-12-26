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

#ifndef PAROSOL_HDF5_READER_H
#define PAROSOL_HDF5_READER_H

#include <hdf5.h>
#include <memory>
#include <string>
#include <vector>

class HDF5Access;

/*! An HDF5 file that all ranks read together.
 *
 * Datasets and groups are given by their full path. HDF5 converts the stored
 * numbers to the requested type. All functions are collective and throw an
 * exception that names the file and the dataset.
 */
class HDF5Reader {
public:
  using Size = hsize_t;
  using Shape = std::vector<Size>;

  explicit HDF5Reader(const std::string &name);
  ~HDF5Reader();
  HDF5Reader(const HDF5Reader &) = delete;
  HDF5Reader &operator=(const HDF5Reader &) = delete;

  bool has(const std::string &path) const;

  //! Extent of a dataset; empty for a scalar.
  Shape shape(const std::string &path) const;

  //! Reads the block at offset with the extent count.
  template <class T>
  std::vector<T> read(const std::string &path, const Shape &offset, const Shape &count) const {
    std::vector<T> values(product(count));
    readBlock(path, nativeType(T()), offset, count, values.data());
    return values;
  }

  //! Reads a small dataset completely on every rank.
  template <class T> std::vector<T> readAll(const std::string &path) const {
    const Shape size = shape(path);
    return read<T>(path, Shape(size.size(), 0), size);
  }

  //! Attributes of a group or dataset. Return fallback if there is none.
  long attribute(const std::string &path, const std::string &name, long fallback) const;
  std::string attribute(const std::string &path, const std::string &name,
                        const std::string &fallback) const;

  [[noreturn]] void fail(const std::string &path, const std::string &message) const;

  static hsize_t product(const Shape &shape) {
    hsize_t result = 1;
    for (hsize_t n : shape)
      result *= n;
    return result;
  }

private:
  void readBlock(const std::string &path, hid_t type, const Shape &offset, const Shape &count,
                 void *values) const;
  static hid_t nativeType(float) { return H5T_NATIVE_FLOAT; }
  static hid_t nativeType(double) { return H5T_NATIVE_DOUBLE; }
  static hid_t nativeType(unsigned short) { return H5T_NATIVE_USHORT; }
  static hid_t nativeType(int) { return H5T_NATIVE_INT; }
  static hid_t nativeType(long) { return H5T_NATIVE_LONG; }

  std::string _name;
  std::unique_ptr<HDF5Access> _access;
};

#endif
