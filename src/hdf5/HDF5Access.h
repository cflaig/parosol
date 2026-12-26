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

#ifndef PAROSOL_HDF5_ACCESS_H
#define PAROSOL_HDF5_ACCESS_H

#include "HDF5Handle.h"
#include <string>

#ifdef PAROSOL_HAS_MPI
#include "MpiAccess.h"
#ifndef H5_HAVE_PARALLEL
#error "A build with MPI needs the parallel variant of HDF5"
#endif
#endif

//! An open file and how its datasets are transferred: by all ranks together, or
//! without MPI by the only one.
class HDF5Access {
public:
  //! flags: of H5Fopen. The file may not open; then opened() is false.
  HDF5Access(const std::string &name, unsigned flags)
      : _file(open(name, flags), H5Fclose), _transfer(H5Pcreate(H5P_DATASET_XFER), H5Pclose) {
#ifdef PAROSOL_HAS_MPI
    H5Pset_dxpl_mpio(_transfer, H5FD_MPIO_COLLECTIVE);
#endif
  }
  bool opened() const { return _file >= 0; }
  hid_t file() const { return _file; }
  hid_t transfer() const { return _transfer; }

private:
  static hid_t open(const std::string &name, unsigned flags) {
    // Errors are reported by exceptions.
    H5Eset_auto(H5E_DEFAULT, nullptr, nullptr);
    const HDF5Handle access(H5Pcreate(H5P_FILE_ACCESS), H5Pclose);
#ifdef PAROSOL_HAS_MPI
    H5Pset_fapl_mpio(access, CommunicatorAccess::mpi(Communicator()), MPI_INFO_NULL);
#endif
    return H5Fopen(name.c_str(), flags, access);
  }

  HDF5Handle _file, _transfer;
};

#endif
