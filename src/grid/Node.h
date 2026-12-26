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

#ifndef PAROSOL_NODE_H
#define PAROSOL_NODE_H

#include "Config.h"

/*! A grid node and, at the same position, the element that starts there.
 *
 * An element has the key of its corner with the smallest coordinates. Nodes
 * without such an element have a w that is not positive. The meaning of w is
 * GridGeometry::material.
 */
struct Node {
  static constexpr double noElement = -1;

  t_octree_key key = 0;
  double w = noElement; //!< material of the element, see Material.h

  bool isElement() const { return w > 0; }
  bool operator<(const Node &other) const { return key < other.key; }
};

#endif
