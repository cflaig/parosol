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

#ifndef PAROSOL_SORT_NODES_H
#define PAROSOL_SORT_NODES_H

#include "Node.h"

#include <vector>

/*! Sorts by key and keeps one node per key, one with an element if there is any.
 * Uses the threads of the rank; the result does not depend on their number. */
void sortUnique(std::vector<Node> &nodes);

//! The same for the nodes of all lists together, which are emptied.
std::vector<Node> sortUnique(std::vector<std::vector<Node>> lists);

#endif
