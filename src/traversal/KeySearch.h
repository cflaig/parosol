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

#ifndef PAROSOL_KEY_SEARCH_H
#define PAROSOL_KEY_SEARCH_H

#include "Node.h"
#include <algorithm>

/*! Index of a key that exists in the sorted nodes at or behind start.
 *
 * Scans the next 8 entries, where about three quarters of the searches for
 * element corners end, then gallops with factor 8 and finishes with a binary
 * search.
 */
inline t_index searchFrom(const Node *nodes, t_index size, t_index start, t_octree_key key) {
  for (int k = 0; k < 8 && start != size; ++k, ++start)
    if (!(nodes[start].key < key))
      return start;

  t_index end = size;
  for (t_index step = 1; size - start > step; step *= 8) {
    if (key < nodes[start + step].key) {
      end = start + step;
      break;
    }
    start += step;
  }
  return t_index(std::lower_bound(nodes + start, nodes + end, Node{key}) - nodes);
}

#endif
