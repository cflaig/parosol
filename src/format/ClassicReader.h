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

#ifndef PAROSOL_CLASSIC_READER_H
#define PAROSOL_CLASSIC_READER_H

#include "Communicator.h"
#include "HDF5Reader.h"
#include "ImageModel.h"
#include "RankGrid.h"
#include <string>

//! Reads the group /Image_Data of an HDF5 file, see doc/file_format.md.
class ClassicReader : public ImageReader {
public:
  //! Highest version of the format that this reader understands. Files without
  //! a version have version 1.
  static constexpr long version = 1;

  explicit ClassicReader(const std::string &filename) : _file(filename), _ranks(_comm) {}

  ImageModel Read() override;

private:
  void ReadImage(ImageModel &model) const;
  std::vector<NodalValue> ReadNodalValues(const std::string &name, const t_coord *voxels) const;
  double ReadPoissonRatio() const;
  //! Combines the moduli with the Poisson's ratios of the voxels, if the file
  //! has them and they differ.
  void ReadPoissonImage(ImageModel &model) const;

  HDF5Reader _file;
  const Communicator _comm;
  const RankGrid _ranks; // each reads a block of the image
};

#endif /* PAROSOL_CLASSIC_READER_H */
