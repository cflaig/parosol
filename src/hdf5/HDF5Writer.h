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

#ifndef PAROSOL_HDF5_WRITER_H
#define PAROSOL_HDF5_WRITER_H

#include <hdf5.h>
#include <memory>
#include <string>

class HDF5Access;

/*! Adds datasets to an HDF5 file that exists, all ranks together.
 *
 * Datasets are given by their full path; missing groups are created. A dataset
 * of the same type and size is overwritten, another one is replaced. All
 * functions are collective and throw an exception that names the file and the
 * dataset. The destructor closes the file.
 */
class HDF5Writer {
public:
  //! Which rows of a table belong to this rank.
  struct Rows {
    long total;  //!< of all ranks
    long offset; //!< first row of this rank
    long count;  //!< may be 0
  };

  explicit HDF5Writer(const std::string &name);
  ~HDF5Writer();
  HDF5Writer(const HDF5Writer &) = delete;
  HDF5Writer &operator=(const HDF5Writer &) = delete;

  //! Writes a table with two dimensions; values holds the rows of this rank.
  template <class T>
  void write(const std::string &path, const T *values, const Rows &rows, int columns) {
    writeTable(path, nativeType(T()), values, rows, columns);
  }

  //! Writes one number without dimensions, the same on all ranks.
  template <class T> void writeScalar(const std::string &path, T value) {
    writeNumber(path, nativeType(T()), &value);
  }

private:
  void writeTable(const std::string &path, hid_t type, const void *values, const Rows &rows,
                  int columns);
  void writeNumber(const std::string &path, hid_t type, const void *value);
  hid_t openDataset(const std::string &path, hid_t type, hid_t space);
  //! All ranks throw if it is false on one of them. Collective.
  void check(bool good, const std::string &path) const;
  static hid_t nativeType(float) { return H5T_NATIVE_FLOAT; }
  static hid_t nativeType(double) { return H5T_NATIVE_DOUBLE; }
  static hid_t nativeType(int) { return H5T_NATIVE_INT; }

  std::string _name;
  std::unique_ptr<HDF5Access> _access;
};

#endif
