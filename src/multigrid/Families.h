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

#ifndef PAROSOL_FAMILIES_H
#define PAROSOL_FAMILIES_H

#include "Grid.h"
#include "Threads.h"

/*! Calls visit(part, first, end) for the owned fine nodes with the same parent,
 * which follow each other on every curve. The parts run in threads and have
 * whole families, in the order of the curve. */
template <class Curve, class Visit>
void forEachFamily(const Grid<Curve> &fine, int parts, Visit visit) {
  const std::vector<Node> &nodes = fine.nodes();
  const t_index owned = fine.nrOwned();
  auto parent = [&](t_index i) { return Curve::parent(nodes[i].key); };
  threads::forEachPart(parts, [&](int part) {
    auto start = [&](int p) {
      t_index i = t_index(size_t(owned) * p / parts);
      while (i > 0 && i < owned && parent(i) == parent(i - 1))
        ++i;
      return i;
    };
    const t_index last = start(part + 1);
    for (t_index i = start(part); i < last;) {
      const t_index first = i;
      while (i < last && parent(i) == parent(first))
        ++i;
      visit(part, first, i);
    }
  });
}
//! A sensible number of parts for it.
template <class Curve> int familyParts(const Grid<Curve> &fine) {
  return threads::partsFor(fine.nrOwned(), 4096);
}

#endif
