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

#ifndef PAROSOL_RESULT_WRITER_H
#define PAROSOL_RESULT_WRITER_H

#include <Eigen/Core>
#include <functional>
#include <limits>

//! The results of an analysis.
struct Frame {
  Eigen::VectorXd *displacement = nullptr; //!< a writer may update the ghosts
  //! Computed only when a format writes them, since they need memory.
  std::function<Eigen::VectorXd()> forces;
};

//! Interface of the output formats. All functions are collective.
class ResultWriter {
public:
  //! The formats number the nodes with 32 bits.
  static constexpr long mostNodes = std::numeric_limits<int>::max();

  virtual ~ResultWriter() = default;
  virtual void WriteMesh() = 0;
  virtual void Write(const Frame &frame) = 0;
};

#endif
