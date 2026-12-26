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

#ifndef CONFIG_H
#define CONFIG_H

#include <iostream>

/* 32bit is enough for the index */
/// type of the local array index
typedef unsigned int t_index;

/// type of the coordinate
typedef unsigned int t_coord;

/// type of the octree key
typedef long t_octree_key;

// cout only on cpunode 0. msg is not evaluated on the others: nothing collective in it!
#define PCOUT(PID, msg)                                                        \
  if (PID == 0)                                                                \
    std::cout << msg;

#endif /*CONFIG_H*/
