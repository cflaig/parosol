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

#ifndef PAROSOL_PARTITION_H
#define PAROSOL_PARTITION_H

#include "KeyRanges.h"
#include "Node.h"

#include <vector>

/*! Gives every rank a piece of the curve with about the same number of nodes, the
 * smallest keys to rank 0, and returns the pieces.
 *
 * nodes must be sorted. Afterwards a rank has the nodes of its piece, sorted and
 * without duplicates; one with an element replaces those without. All pieces
 * start at multiples of cellNodes, so that no cell is split. With several ranks,
 * the nodes before the first element of a rank are dropped: they belong to
 * elements of lower ranks, which request them again as ghosts. So a rank
 * without elements has no nodes. Collective.
 */
KeyRanges distributeNodes(std::vector<Node> &nodes, int cellNodes = 1);

#endif
