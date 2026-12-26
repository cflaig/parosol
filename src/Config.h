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

/* 32bit is enough for the index */
/// type of the local array index
typedef unsigned int t_index;

/// type of the coordinate
typedef unsigned int t_coord;

/// type of the octree key
typedef long t_octree_key;

/* For the few functions inside the element loops. Compilers stop inlining them
 * once several loops call them, which costs up to 10 % of the solving time. */
#define PAROSOL_ALWAYS_INLINE __attribute__((always_inline)) inline

#endif /*CONFIG_H*/
