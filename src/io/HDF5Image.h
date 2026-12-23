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

#ifndef HDF5IMAGE_H
#define HDF5IMAGE_H

#include "CPULayout.h"
#include "GReader.hpp"
#include "ImageModel.h"
#include <string>

//! Reads the group /Image_Data of an HDF5 file, see doc/file_format.md.
class HDF5Image : public ImageReader {
public:
  HDF5Image(const std::string &filename, const CPULayout &layout)
      : _file(filename), _layout(layout) {}

  ImageModel Read() override;

private:
  std::vector<NodalValue> ReadNodalValues(HDF5_GReader &reader,
                                          const std::string &name) const;
  std::string _file;
  const CPULayout &_layout;
};

#endif /* HDF5IMAGE_H */
