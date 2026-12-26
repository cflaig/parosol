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

#ifndef PAROSOL_HDF5_HANDLE_H
#define PAROSOL_HDF5_HANDLE_H

#include <hdf5.h>

//! Closes an HDF5 object at the end of the scope.
class HDF5Handle {
public:
  HDF5Handle(hid_t id, herr_t (*close)(hid_t)) : _id(id), _close(close) {}
  ~HDF5Handle() {
    if (_id >= 0)
      _close(_id);
  }
  HDF5Handle(const HDF5Handle &) = delete;
  HDF5Handle &operator=(const HDF5Handle &) = delete;
  operator hid_t() const { return _id; }

private:
  hid_t _id;
  herr_t (*_close)(hid_t);
};

#endif
