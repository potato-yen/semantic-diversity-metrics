/** Six unit vectors in degrees. Removing -5° and copying 65° raises the mean pairwise distance. */
export const REVERSAL_BEFORE = [-25, -15, -5, 5, 15, 65];
export const REMOVED_INDEX = 2;
export const SOURCE_INDEX = 5;
export const REVERSAL_AFTER = REVERSAL_BEFORE.map((angle, i) => (i === REMOVED_INDEX ? 65 : angle));
