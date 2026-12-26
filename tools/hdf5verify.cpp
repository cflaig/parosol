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

// Lists the nodes with a boundary condition that belong to no element, in the
// group /Image_Data of an HDF5 file (doc/file_format.md). One process.
// Returns 0 if there are none, 1 if there are some, 2 on errors.

#include "Communicator.h"
#include "HDF5Reader.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static long verify(const HDF5Reader &file, const std::vector<float> &image,
                   const HDF5Reader::Shape &size, const std::string &name) {
  const std::string path = "/Image_Data/" + name + "_Coordinates";
  if (!file.has(path))
    return 0;
  const std::vector<int> rows = file.readAll<int>(path); // z, y, x, direction
  long bad = 0;
  for (size_t i = 0; i + 3 < rows.size(); i += 4) {
    bool used = false;
    for (int k = 0; k < 8; ++k) { // the voxels around the node
      const long z = rows[i] - (k & 1), y = rows[i + 1] - (k >> 1 & 1), x = rows[i + 2] - (k >> 2);
      if (z >= 0 && y >= 0 && x >= 0 && z < long(size[0]) && y < long(size[1]) && x < long(size[2]))
        used = used || image[(z * size[1] + y) * size[2] + x] != 0;
    }
    if (used)
      continue;
    ++bad;
    std::cout << name << ": no element at node x " << rows[i + 2] << " y " << rows[i + 1] << " z "
              << rows[i] << " direction " << rows[i + 3] << "\n";
  }
  return bad;
}

int main(int argc, char *argv[]) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " file.h5\n";
    return 2;
  }
  const ParallelSession session(argc, argv);
  int status = 2;
  try {
    const HDF5Reader file(argv[1]);
    const std::string path = "/Image_Data/Image";
    const HDF5Reader::Shape size = file.shape(path);
    if (size.size() != 3)
      file.fail(path, "must have three dimensions (z, y, x)");
    const std::vector<float> image = file.readAll<float>(path);
    const long bad = verify(file, image, size, "Fixed_Displacement") +
                     verify(file, image, size, "Loaded_Nodes");
    std::cout << bad << " boundary conditions without an element\n";
    status = bad > 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
  }
  return status;
}
