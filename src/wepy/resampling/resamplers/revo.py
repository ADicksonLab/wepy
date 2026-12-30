# Standard Library
import itertools as it
# Standard Library
import multiprocessing as mulproc
import random as rand

# Third Party Library
import numpy as np

# First Party Library
from wepy.resampling.resamplers.clone_merge import CloneMergeResampler


class REVOResampler(CloneMergeResampler):
    r"""Resampler implementing the REVO algorithm.

    You can find more detailed information in the paper "REVO:
    Resampling of ensembles by variation optimization" but
    briefly:

    REVO is a Weighted Ensemble based enhanced sampling algorithm
    which uses cloning and merging to create ensembles of diverse
    trajectories without defining any regions. It instead optimizes a
    measure of “variation” that depends on the pairwise distances
    between the walkers and their weights.


    REVO solves this optimization problem using a greedy algorithm
    which at each step selects best walkers for resampling operations
    (cloning and merging) in order to maximize the "trajectory
    variation".

    The trajectory variation is defined as


    .. math::
        V = \sum_{i} V_i = \sum_i \sum_{j}(\frac{d_{ij}}{d_0})
        ^{\alpha}\phi_i\phi_j

    where

    :math:`V_i` : the trajectory variation value of walker `i`

    :math:`d_{ij}` : the distance between walker i and j
    according the distance metric

    :math:`\alpha` : modulates the influence of the distances in the
    variation calculation

    :math:`d_0` : the characteristic distance and is used to make the
    equation unitless.

    :math:`\phi` : is a non-negative function which is a measure of
    the relative importance of the walker and is referred to as a
    "novelty function".  Here it is a function of a walker's weight.

    Furthermore REVO needs the following parameters:

       pmin: the minimum statistical weight. REVO does not clone
       walkers with a weight less than pmin.

       pmax: The maximum statistical weight. It prevents the
       accumulation of too much weight in one walker.

       merge_dist: This is the merge-distance threshold. The distance
        between merged walkers should be less than this value. It can be
        disabled by setting it to ``None`` when ``n_merge_max`` is used.

       n_merge_max: The maximum number of merge events in one resampling
        cycle. If ``None``, the number of merges is not capped.

    The resample function, called during every cycle, takes the
    ensemble of walkers and performs the follow steps:

       - Calculate the pairwise all-to-all distance matrix using the distance metric
       - Decides which walkers should be merged or cloned
       - Applies the cloning and merging decisions to get the resampled walkers
       - Creates the resampling data that includes
       - distance_matrix : the calculated all-to-all distance matrix

           - n_walkers : the number of walkers. number of walkers is
             kept constant thought the resampling.

           - variation : the final value of trajectory variation

    The algorithm saves the records of cloning and merging
    information in resampling data.

    Only the net clones and merges are recorded in the resampling records.

    """

    # fields for resampler data
    RESAMPLING_FIELDS = CloneMergeResampler.RESAMPLING_FIELDS
    RESAMPLING_SHAPES = CloneMergeResampler.RESAMPLING_SHAPES  # + (Ellipsis,)
    RESAMPLING_DTYPES = CloneMergeResampler.RESAMPLING_DTYPES  # + (np.int,)

    # fields that can be used for a table like representation
    RESAMPLING_RECORD_FIELDS = CloneMergeResampler.RESAMPLING_RECORD_FIELDS

    # fields for resampling data
    RESAMPLER_FIELDS = CloneMergeResampler.RESAMPLER_FIELDS + (
        "num_walkers",
        "distance_matrix",
        "variation",
    )
    RESAMPLER_SHAPES = CloneMergeResampler.RESAMPLER_SHAPES + (
        (1,),
        Ellipsis,
        (1,),
    )
    RESAMPLER_DTYPES = CloneMergeResampler.RESAMPLER_DTYPES + (
        int,
        float,
        float,
    )

    # fields that can be used for a table like representation
    RESAMPLER_RECORD_FIELDS = CloneMergeResampler.RESAMPLER_RECORD_FIELDS + (
        "variation",
    )

    def __init__(
        self,
        merge_dist=None,
        char_dist=None,
        distance=None,
        init_state=None,
        weights=True,
        merge_alg="pairs",
        pmin=1e-12,
        pmax=0.1,
        dist_exponent=4,
        seed=None,
        num_proc=1,
        n_merge_max=5,
        store_projections=True,
        **kwargs
    ):
        """Constructor for the REVO Resampler.

        Parameters
        ----------

        dist_exponent : int
          The distance exponent that modifies distance and weight novelty
          relative to each other in the variation equation.

        merge_dist : float or None
            The merge distance threshold. Units should be the same as
            the distance metric. ``None`` disables distance filtering.

        n_merge_max : int or None, default 5
            Maximum number of accepted merge events per resampling cycle.
            ``None`` leaves the number of merges uncapped. This can be used
            as the resampling cutoff instead of ``merge_dist`` by passing
            ``merge_dist=None``.

        store_projections : bool, optional
            Store the numeric values returned by ``distance.image`` as
            ``walker_projections`` in the resampler record. This is intended
            for projector-based distance metrics such as tICA distances.
            The original stacked array shape is stored separately as
            ``walker_projection_shape``. The default is ``True``.

        char_dist : float
            The characteristic distance value. It is calculated by
            running a single dynamic cycle and then calculating the
            average distance between all walkers. Units should be the
            same as the distance metric.

        distance : object implementing Distance
            The distance metric to compare walkers.

        weights : bool
            Turns off or on the weight novelty in
            calculating the variation equation. When weight is
            False, the value of the novelty function is set to 1 for all
            walkers.

        merge_alg : string
            Indication of which algorithm is used to find pairs to merge.

            'pairs' (default) indicates that a list of all suitable pairs is generated,
            and the pair that minimizes the expected variation loss is chosen.

            'greedy' indicates that first the lowest variation walker is
            selected, and this is attempted to be merged with the closest
            suitable walker

        init_state : WalkerState object
            Used for automatically determining the state image shape.

        seed : None or int, optional
            The random seed. If None, the system (random) one will be used.

        num_proc : int, optional
            The number of processors used to calculate the walker images
            and all-to-all distances.

        """

        # call the init methods in the CloneMergeResampler
        # superclass. We set the min and max number of walkers to be
        # constant
        super().__init__(
            pmin=pmin,
            pmax=pmax,
            min_num_walkers=Ellipsis,
            max_num_walkers=Ellipsis,
            **kwargs
        )

        assert distance is not None, "Distance object must be given."
        assert char_dist is not None, "Characteristic distance value (d0) must be given"
        assert init_state is not None, "An initial state must be given."

        # ln(probability_min)
        self.lpmin = np.log(self.pmin / 100)
        self.dist_exponent = dist_exponent

        self.merge_dist = np.inf if merge_dist is None else merge_dist
        self.merge_alg = merge_alg

        if n_merge_max is not None:
            if isinstance(n_merge_max, (bool, np.bool_)) or not isinstance(
                n_merge_max, (int, np.integer)
            ):
                raise TypeError("n_merge_max must be a non-negative integer or None")
            if n_merge_max < 0:
                raise ValueError("n_merge_max must be non-negative")
            n_merge_max = int(n_merge_max)
        self.n_merge_max = n_merge_max

        if not isinstance(store_projections, (bool, np.bool_)):
            raise TypeError("store_projections must be a boolean")
        self.store_projections = bool(store_projections)

        if self.store_projections:
            self.RESAMPLER_FIELDS = CloneMergeResampler.RESAMPLER_FIELDS + (
                "num_walkers",
                "distance_matrix",
                "walker_projections",
                "walker_projection_shape",
                "variation",
            )
            self.RESAMPLER_SHAPES = CloneMergeResampler.RESAMPLER_SHAPES + (
                (1,),
                Ellipsis,
                Ellipsis,
                Ellipsis,
                (1,),
            )
            self.RESAMPLER_DTYPES = CloneMergeResampler.RESAMPLER_DTYPES + (
                int,
                float,
                float,
                int,
                float,
            )

        # the distance metric
        self.distance = distance

        # the characteristic distance, char_dist
        self.char_dist = char_dist

        # setting the random seed
        self.seed = seed
        if seed is not None:
            rand.seed(seed)

        # setting the weights parameter
        self.weights = weights

        # setting the number of processors
        self.num_proc = num_proc

    def _novelty(self, walker_weight, num_walker_copy):
        """Calculates the novelty function value.

        Parameters
        ----------

        walker_weight : float
            The weight of the walker.

        num_walker_copy : int
          The number of copies of the walker.

        Returns
        -------
        novelty : float
        The calcualted value of novelty for the given walker.

        """

        novelty = 0
        if walker_weight > 0 and num_walker_copy > 0:
            if self.weights:
                novelty = np.log(walker_weight / num_walker_copy) - self.lpmin
            else:
                novelty = 1

        if novelty < 0:
            novelty = 0

        return novelty

    def _calc_variation(self, walker_weights, num_walker_copies, distance_matrix):
        """Calculates the variation value.

        Parameters
        ----------

        walker_weights : list of float
            The weights of all walkers. The sum of all weights should be 1.0.

        num_walker_copies : list of int
            The number of copies of each walker.
            0 means the walker is not exists anymore.
            1 means there is one of the this walker.
            >1 means it should be cloned to this number of walkers.

        distance_matrix : list of arraylike of shape (num_walkers)

        Returns
        -------
        variation : float
           The calculated variation value.

        walker_variations : arraylike of shape (num_walkers)
           The Vi value of each walker.

        """

        num_walkers = len(walker_weights)

        # set the novelty values
        walker_novelties = np.array(
            [
                self._novelty(walker_weights[i], num_walker_copies[i])
                for i in range(num_walkers)
            ]
        )

        # the value to be optimized
        variation = 0

        # the walker variation values (Vi values)
        walker_variations = np.zeros(num_walkers)

        # calculate the variation and walker variation values
        for i in range(num_walkers - 1):
            if num_walker_copies[i] > 0:
                for j in range(i + 1, num_walkers):
                    if num_walker_copies[j] > 0:
                        partial_variation = (
                            (
                                (distance_matrix[i][j] / self.char_dist)
                                ** self.dist_exponent
                            )
                            * walker_novelties[i]
                            * walker_novelties[j]
                        )

                        variation += (
                            partial_variation
                            * num_walker_copies[i]
                            * num_walker_copies[j]
                        )
                        walker_variations[i] += partial_variation * num_walker_copies[j]
                        walker_variations[j] += partial_variation * num_walker_copies[i]

        return variation, walker_variations

    def _calc_variation_loss(self, walker_variation, weights, eligible_pairs):
        """Calculates the loss to variation through merging of eligible walkers.

        Parameters
        ----------

        walker_variations : arraylike of shape (num_walkers)
           The Vi value of each walker.

        weights : list of float
            The weights of all walkers. The sum of all weights should be 1.0.

        eligible_pairs : list of tuples
            Pairs of walker indexes that meet the criteria for merging.

        Returns
        -------

        variation_loss_list : tuple
            A tuple of the walker merge pair indicies that meet the criteria
            for merging and minimize variation loss.
        """

        v_loss_min = np.inf

        min_loss_pair = ()

        for pair in eligible_pairs:
            walker_i = pair[0]
            walker_j = pair[1]

            wt_i = weights[walker_i]
            wt_j = weights[walker_j]

            v_i = walker_variation[walker_i]
            v_j = walker_variation[walker_j]

            v_loss = (wt_j * v_i + wt_i * v_j) / (wt_i + wt_j)

            if v_loss < v_loss_min:
                min_loss_pair = pair

                v_loss_min = v_loss

        return min_loss_pair

    def _find_eligible_merge_pairs(
        self, weights, distance_matrix, max_var_idx, num_walker_copies
    ):
        """Find pairs of walkers that are eligible to be merged.

        Parameters
        ----------

        weights : list of float
            The weights of all walkers. The sum of all weights should be 1.0.

        distance_matrix : list of arraylike of shape (num_walkers)
            The distance between every walker according to the distance metric.

        max_var_idx : float
            The index of the walker that had the highest walker variance
            and is a candidate for cloning.

        num_walker_copies : list of int                                                                                                                                                                                 The number of copies of each walker.
             0 means the walker is not exists anymore.
             1 means there is one of the this walker.                                                                                                                                                                   >1 means it should be cloned to this number of walkers.
        Returns
        -------

        eligible_pairs : list of tuples
            Pairs of walker indexes that meet the criteria for merging.

        """

        eligible_pairs = []

        for i in range(len(weights) - 1):
            for j in range(i + 1, len(weights)):
                if i != max_var_idx and j != max_var_idx:
                    if num_walker_copies[i] == 1 and num_walker_copies[j] == 1:
                        if weights[i] + weights[j] < self.pmax:
                            if distance_matrix[i][j] < self.merge_dist:
                                eligible_pairs.append((i, j))

        return eligible_pairs

    def decide(self, walker_weights, num_walker_copies, distance_matrix):
        """Optimize the trajectory variation by making decisions for resampling.

        Parameters
        ----------

        walker_weights : list of float
            The weights of all walkers. The sum of all weights should be 1.0.

        num_walker_copies : list of int
            The number of copies of each walker.
            0 means the walker is not exists anymore.
            1 means there is one of the this walker.
            >1 means it should be cloned to this number of walkers.

        distance_matrix : list of arraylike of shape (num_walkers)

        Returns
        -------
        variation : float
            The optimized value of the trajectory variation.

        resampling_data : list of dict of str: value
            The resampling records resulting from the decisions.

        """
        num_walkers = len(walker_weights)

        variations = []
        merge_groups = [[] for i in range(num_walkers)]
        walker_clone_nums = [0 for i in range(num_walkers)]

        # make copy of walkers properties
        new_walker_weights = walker_weights.copy()
        new_num_walker_copies = num_walker_copies.copy()

        # calculate the initial variation which will be optimized
        variation, walker_variations = self._calc_variation(
            walker_weights, new_num_walker_copies, distance_matrix
        )
        variations.append(variation)

        # maximize the variance through cloning and merging
        n_merges = 0
        productive = True
        while productive:
            productive = False
            if self.n_merge_max is not None and n_merges >= self.n_merge_max:
                break
            # find min and max walker_variationss, alter new_amp

            # initialize to None, we may not find one of each
            min_idx = None
            max_idx = None

            # selects a walker with minimum walker_variations and a walker with
            # maximum walker_variations walker (distance to other walkers) will be
            # tagged for cloning (stored in maxwind), except if it is
            # already a keep merge target
            max_tups = []
            for i, value in enumerate(walker_variations):
                # 1. must have an amp >=1 which gives the number of clones to be made of it
                # 2. clones for the given amplitude must not be smaller than the minimum probability
                # 3. must not already be a keep merge target
                if (
                    (new_num_walker_copies[i] >= 1)
                    and (
                        new_walker_weights[i] / (new_num_walker_copies[i] + 1)
                        > self.pmin
                    )
                    and (len(merge_groups[i]) == 0)
                ):
                    max_tups.append((value, i))

            if len(max_tups) > 0:
                max_value, max_idx = max(max_tups)

            merge_pair = []
            if self.merge_alg == "pairs":
                pot_merge_pairs = self._find_eligible_merge_pairs(
                    new_walker_weights, distance_matrix, max_idx, new_num_walker_copies
                )
                merge_pair = self._calc_variation_loss(
                    walker_variations, new_walker_weights, pot_merge_pairs
                )
            elif self.merge_alg == "greedy":
                # walker with the lowest walker_variations (distance to other walkers)
                # will be tagged for merging (stored in min_idx)
                min_tups = [
                    (value, i)
                    for i, value in enumerate(walker_variations)
                    if new_num_walker_copies[i] == 1
                    and (new_walker_weights[i] < self.pmax)
                ]

                if len(min_tups) > 0:
                    min_value, min_idx = min(min_tups)

                # does min_idx have an eligible merging partner?
                closewalk = None
                condition_list = np.array([i is not None for i in [min_idx, max_idx]])
                if condition_list.all() and min_idx != max_idx:
                    # get the walkers that aren't the minimum and the max
                    # walker_variations walkers, as candidates for merging
                    closewalks = set(range(num_walkers)).difference([min_idx, max_idx])

                    # remove those walkers that if they were merged with
                    # the min walker_variations walker would violate the pmax
                    closewalks = [
                        idx
                        for idx in closewalks
                        if (new_num_walker_copies[idx] == 1)
                        and (
                            new_walker_weights[idx] + new_walker_weights[min_idx]
                            < self.pmax
                        )
                    ]

                    # if there are any walkers left, get the distances of
                    # the close walkers to the min walker_variations walker if that
                    # distance is less than the maximum merge distance
                    closewalks_dists = []
                    if len(closewalks) > 0:
                        closewalks_dists = [
                            (distance_matrix[min_idx][i], i)
                            for i in closewalks
                            if distance_matrix[min_idx][i] < (self.merge_dist)
                        ]

                    # if any were found set this as the closewalk
                    if len(closewalks_dists) > 0:
                        closedist, closewalk = min(closewalks_dists)
                        merge_pair = [min_idx, closewalk]

            else:
                raise ValueError("Unrecognized value for merge_alg in REVO")

            # did we find a suitable pair to merge?
            if len(merge_pair) != 0:
                min_idx = merge_pair[0]
                closewalk = merge_pair[1]

                # change new_amp
                tempsum = new_walker_weights[min_idx] + new_walker_weights[closewalk]
                new_num_walker_copies[min_idx] = new_walker_weights[min_idx] / tempsum
                new_num_walker_copies[closewalk] = (
                    new_walker_weights[closewalk] / tempsum
                )
                new_num_walker_copies[max_idx] += 1

                # re-determine variation function, and walker_variations values
                new_variation, walker_variations = self._calc_variation(
                    new_walker_weights, new_num_walker_copies, distance_matrix
                )

                if new_variation > variation:
                    variations.append(new_variation)

                    productive = True
                    variation = new_variation

                    # make a decision on which walker to keep
                    # (min_idx, or closewalk), equivalent to:
                    # `random.choices([closewalk, min_idx],
                    #                 weights=[new_walker_weights[closewalk], new_walker_weights[min_idx])`
                    r = rand.uniform(
                        0.0, new_walker_weights[closewalk] + new_walker_weights[min_idx]
                    )

                    # keeps closewalk and gets rid of min_idx
                    if r < new_walker_weights[closewalk]:
                        keep_idx = closewalk
                        squash_idx = min_idx

                    # keep min_idx, get rid of closewalk
                    else:
                        keep_idx = min_idx
                        squash_idx = closewalk

                    # update weight
                    new_walker_weights[keep_idx] += new_walker_weights[squash_idx]
                    new_walker_weights[squash_idx] = 0.0

                    # update new_num_walker_copies
                    new_num_walker_copies[squash_idx] = 0
                    new_num_walker_copies[keep_idx] = 1

                    # add the squash index to the merge group
                    merge_groups[keep_idx].append(squash_idx)

                    # add the indices of the walkers that were already
                    # in the merge group that was just squashed
                    merge_groups[keep_idx].extend(merge_groups[squash_idx])

                    # reset the merge group that was just squashed to empty
                    merge_groups[squash_idx] = []

                    # increase the number of clones that the cloned
                    # walker has
                    walker_clone_nums[max_idx] += 1
                    n_merges += 1

                    # new variation for starting new stage
                    new_variation, walker_variations = self._calc_variation(
                        new_walker_weights, new_num_walker_copies, distance_matrix
                    )
                    variations.append(new_variation)

                # if not productive
                else:
                    new_num_walker_copies[min_idx] = 1
                    new_num_walker_copies[closewalk] = 1
                    new_num_walker_copies[max_idx] -= 1

        # given we know what we want to clone to specific slots
        # (squashing other walkers) we need to determine where these
        # squashed walkers will be merged
        walker_actions = self.assign_clones(merge_groups, walker_clone_nums)

        # because there is only one step in resampling here we just
        # add another field for the step as 0 and add the walker index
        # to its record as well
        for walker_idx, walker_record in enumerate(walker_actions):
            walker_record["step_idx"] = np.array([0])
            walker_record["walker_idx"] = np.array([walker_idx])

        return walker_actions, variations[-1]

    def _all_to_all_distance(self, walkers):
        """Calculate the pairwise all-to-all distances between walkers.

        Parameters
        ----------
        walkers : list of walkers


        Returns
        -------
        distance_matrix : list of arraylike of shape (num_walkers)

        images : list of image obeject

        """
        # initialize an all-to-all matrix, with 0.0 for self distances
        dist_mat = np.zeros((len(walkers), len(walkers)))

        # make images for all the walker states for us to compute distances on
        if self.num_proc > 1:
            pool = mulproc.Pool(self.num_proc)
            images = pool.map(self.distance.image, [walker.state for walker in walkers])
        else:
            images = []
            for walker in walkers:
                image = self.distance.image(walker.state)
                images.append(image)

        # get the combinations of indices for all walker pairs
        for i, j in it.combinations(range(len(images)), 2):
            # calculate the distance between the two walkers
            dist = self.distance.image_distance(images[i], images[j])

            # save this in the matrix in both spots
            dist_mat[i][j] = dist
            dist_mat[j][i] = dist

        return [walker_dists for walker_dists in dist_mat], images

    def resample(self, walkers):
        """Resamples walkers based on REVO algorithm

        Parameters
        ----------
        walkers : list of walkers


        Returns
        -------
        resampled_walkers : list of resampled_walkers

        resampling_data : list of dict of str: value
            The resampling records resulting from the decisions.

        resampler_data :list of dict of str: value
            The resampler records resulting from the resampler actions.

        """

        # initialize the parameters
        num_walkers = len(walkers)
        walker_weights = [walker.weight for walker in walkers]

        # Needs to be floats to do partial amps during second variation calculations.
        num_walker_copies = np.ones(num_walkers)

        # calculate distance matrix
        distance_matrix, images = self._all_to_all_distance(walkers)

        # determine cloning and merging actions to be performed, by
        # maximizing the variation, i.e. the Decider
        resampling_data, variation = self.decide(
            walker_weights, num_walker_copies, distance_matrix
        )

        # convert the target idxs and decision_id to feature vector arrays
        for record in resampling_data:
            record["target_idxs"] = np.array(record["target_idxs"])
            record["decision_id"] = np.array([record["decision_id"]])

        # actually do the cloning and merging of the walkers
        resampled_walkers = self.DECISION.action(walkers, [resampling_data])

        # There is one resampler record per cycle.
        resampler_record = {
            "distance_matrix": np.ravel(np.asarray(distance_matrix, dtype=float)),
            "num_walkers": np.array([num_walkers]),
            "variation": np.array([variation]),
        }

        if self.store_projections:
            try:
                projection_array = np.asarray(images, dtype=float)
            except (TypeError, ValueError) as err:
                raise ValueError(
                    "store_projections=True requires distance.image(state) to "
                    "return numeric arrays with a consistent shape for every walker"
                ) from err

            resampler_record["walker_projections"] = np.ravel(projection_array)
            resampler_record["walker_projection_shape"] = np.asarray(
                projection_array.shape, dtype=int
            )

        resampler_data = [resampler_record]

        return resampled_walkers, resampling_data, resampler_data
class REVOProjectionResampler(REVOResampler):
    r"""Resampler implementing a modified REVO algorithm that works in a
    projection space.  The distance between walkers in the projection space
    is used to guide merging, and a sum of "single-body" terms is used
    as the variation function V.  The single-body terms are also calculated 
    using the walker projections.

    This algorithm was originally proposed here:
    https://doi.org/10.1063/5.0239713

    The objective function in that work was defined as
    .. math::
        V = \sum_{i} V_i = \sum_i \frac{1}{d^i_{\text{from_target}}}

    and here it is implemented such that any quantity can be used
    for V_i that depends solely on walker i.

    As in the original REVO, this algorithm needs the following parameters:
proximity_score
       pmin: the minimum statistical weight. REVO does not clone
       walkers with a weight less than pmin.

       pmax: The maximum statistical weight. It prevents the
       accumulation of too much weight in one walker.

       merge_dist: This is the merge-distance threshold. The distance
        between merged walkers should be less than this value.

    The resample function, called during every cycle, takes the
    ensemble of walkers and performs the follow steps:

       - Evaluates V_i for each walker
       - Decides which walkers should be merged or cloned
       - Applies the cloning and merging decisions to get the resampled walkers
       - Creates the resampling data that includes
       
           - n_walkers : the number of walkers. number of walkers is
             kept constant thought the resampling.

           - walker_variations : the Vi values for each walker

           - walker_projections : the projections for each walker

           - variation : the final value of trajectory variation (V)

    The algorithm saves the records of cloning and merging
    information in resampling data.

    Only the net clones and merges are recorded in the resampling records.

    """

    # fields that can be used for a table like representation
    RESAMPLING_RECORD_FIELDS = CloneMergeResampler.RESAMPLING_RECORD_FIELDS

    # fields for resampling data
    RESAMPLER_FIELDS = CloneMergeResampler.RESAMPLER_FIELDS + (
        "num_walkers",
        "walker_variations",
        "walker_projections",
        "walker_projection_shape",
        "variation",
    )
    RESAMPLER_SHAPES = CloneMergeResampler.RESAMPLER_SHAPES + (
        (1,),
        Ellipsis,
        Ellipsis,
        Ellipsis,
        (1,),
    )
    RESAMPLER_DTYPES = CloneMergeResampler.RESAMPLER_DTYPES + (
        int,
        float,
        float,
        int,
        float,
    )

    # fields that can be used for a table like representation
    RESAMPLER_RECORD_FIELDS = CloneMergeResampler.RESAMPLER_RECORD_FIELDS + (
        "variation",
    )

    def __init__(
        self,
        merge_dist=None,
        projector=None,
        max_function=None,
        init_state=None,
        merge_alg="pairs",
        pmin=1e-12,
        pmax=0.1,
        seed=None,
        num_proc=1,
        n_merge_max=5,
        **kwargs
    ):
        """Constructor for the REVO Property Resampler.

        Parameters
        ----------

        merge_dist : float or None
            The merge distance threshold. Will be compared with Euclidean
            distances between projection values, e.g.:
            np.sqrt(np.sum(np.square(p1-p2))). ``None`` disables distance
            filtering.

        n_merge_max : int or None, default 5
            Maximum number of accepted merge events per resampling cycle.
            ``None`` leaves the number of merges uncapped. This can be used
            as the resampling cutoff instead of ``merge_dist`` by passing
            ``merge_dist=None``.

        projector : object implementing Project
            The object that projects walkers into a reduced dimensional space.

        max_function : function (float, np.array) -> float
            Uses the weight and a projection for one walker (np.array) as input, returns Vi.
            The resampler will promote maximization of this quantity.

        merge_alg : string
            Indication of which algorithm is used to find pairs to merge.

            'pairs' (default) indicates that a list of all suitable pairs is generated,
            and the pair that minimizes the expected variation loss is chosen.

            'greedy' indicates that first the lowest variation walker is
            selected, and this is attempted to be merged with the closest
            suitable walker

        init_state : WalkerState object
            Used for automatically determining the state image shape.

        seed : None or int, optional
            The random seed. If None, the system (random) one will be used.

        num_proc : int, optional
            The number of processors used to calculate the walker images
            and all-to-all distances.

        """

        # call the init methods in the CloneMergeResampler
        # superclass. We set the min and max number of walkers to be
        # constant
        super(REVOResampler,self).__init__(
            pmin=pmin,
            pmax=pmax,
            min_num_walkers=Ellipsis,
            max_num_walkers=Ellipsis,
            **kwargs
        )

        assert projector is not None, "Projector object must be given."
        assert max_function is not None, "Maximization function must be given"
        assert init_state is not None, "An initial state must be given."

        self.merge_dist = np.inf if merge_dist is None else merge_dist
        self.merge_alg = merge_alg

        if n_merge_max is not None:
            if isinstance(n_merge_max, (bool, np.bool_)) or not isinstance(
                n_merge_max, (int, np.integer)
            ):
                raise TypeError("n_merge_max must be a non-negative integer or None")
            if n_merge_max < 0:
                raise ValueError("n_merge_max must be non-negative")
            n_merge_max = int(n_merge_max)
        self.n_merge_max = n_merge_max

        # the projector function
        self.projector = projector

        # the maximization function
        self.max_function = max_function

        # setting the random seed
        self.seed = seed
        if seed is not None:
            rand.seed(seed)

        # setting the number of processors
        self.num_proc = num_proc

    def _calc_variation(self, walker_weights, num_walker_copies, projection_list):
        """Calculates the variation value.

        Parameters
        ----------

        walker_weights : list of float
            The weights of all walkers. The sum of all weights should be 1.0.

        num_walker_copies : list of int
            The number of copies of each walker.
            0 means the walker does not exist anymore.
            1 means there is one copy of this walker.
            >1 means it will be cloned to this number of walkers.

        distance_matrix : list of arraylike of shape (num_walkers)

        Returns
        -------
        variation : float
           The calculated variation value.

        walker_variations : arraylike of shape (num_walkers)
           The Vi value of each walker.

        """

        num_walkers = len(walker_weights)

        # the value to be optimized
        variation = 0

        # the walker variation values (Vi values)
        walker_variations = np.zeros(num_walkers)

        # calculate the variation and walker variation values
        for i in range(num_walkers):
            if num_walker_copies[i] > 0:
                variation += num_walker_copies[i]*self.max_function(walker_weights[i]/num_walker_copies[i],projection_list[i])
                walker_variations[i] = self.max_function(walker_weights[i]/num_walker_copies[i],projection_list[i])

        return variation, walker_variations

    def decide(self, walker_weights, num_walker_copies, distance_matrix, projection_list):
        """Optimize the trajectory variation by making decisions for resampling.

        Parameters
        ----------

        walker_weights : list of float
            The weights of all walkers. The sum of all weights should be 1.0.

        num_walker_copies : list of int
            The number of copies of each walker.
            0 means the walker is not exists anymore.
            1 means there is one of the this walker.
            >1 means it should be cloned to this number of walkers.

        distance_matrix : list of arraylike of shape (num_walkers)

        Returns
        -------
        variation : float
            The optimized value of the trajectory variation.

        resampling_data : list of dict of str: value
            The resampling records resulting from the decisions.

        """
        num_walkers = len(walker_weights)

        variations = []
        merge_groups = [[] for i in range(num_walkers)]
        walker_clone_nums = [0 for i in range(num_walkers)]

        # make copy of walkers properties
        new_walker_weights = walker_weights.copy()
        new_num_walker_copies = num_walker_copies.copy()

        # calculate the initial variation which will be optimized
        variation, walker_variations = self._calc_variation(
            walker_weights, new_num_walker_copies, projection_list
        )
        variations.append(variation)

        # maximize the variance through cloning and merging
        n_merges = 0
        productive = True
        while productive:
            productive = False
            if self.n_merge_max is not None and n_merges >= self.n_merge_max:
                break
            # find min and max walker_variationss, alter new_amp

            # initialize to None, we may not find one of each
            min_idx = None
            max_idx = None

            # selects a walker with minimum walker_variations and a walker with
            # maximum walker_variations walker (distance to other walkers) will be
            # tagged for cloning (stored in maxwind), except if it is
            # already a keep merge target
            max_tups = []
            for i, value in enumerate(walker_variations):
                # 1. must have an amp >=1 which gives the number of clones to be made of it
                # 2. clones for the given amplitude must not be smaller than the minimum probability
                # 3. must not already be a keep merge target
                if (
                    (new_num_walker_copies[i] >= 1)
                    and (
                        new_walker_weights[i] / (new_num_walker_copies[i] + 1)
                        > self.pmin
                    )
                    and (len(merge_groups[i]) == 0)
                ):
                    max_tups.append((value, i))

            if len(max_tups) > 0:
                max_value, max_idx = max(max_tups)

            merge_pair = []
            if self.merge_alg == "pairs":
                pot_merge_pairs = self._find_eligible_merge_pairs(
                    new_walker_weights, distance_matrix, max_idx, new_num_walker_copies
                )
                merge_pair = self._calc_variation_loss(
                    walker_variations, new_walker_weights, pot_merge_pairs
                )
            elif self.merge_alg == "greedy":
                # walker with the lowest walker_variations (distance to other walkers)
                # will be tagged for merging (stored in min_idx)
                min_tups = [
                    (value, i)
                    for i, value in enumerate(walker_variations)
                    if new_num_walker_copies[i] == 1
                    and (new_walker_weights[i] < self.pmax)
                ]

                if len(min_tups) > 0:
                    min_value, min_idx = min(min_tups)

                # does min_idx have an eligible merging partner?
                closewalk = None
                condition_list = np.array([i is not None for i in [min_idx, max_idx]])
                if condition_list.all() and min_idx != max_idx:
                    # get the walkers that aren't the minimum and the max
                    # walker_variations walkers, as candidates for merging
                    closewalks = set(range(num_walkers)).difference([min_idx, max_idx])

                    # remove those walkers that if they were merged with
                    # the min walker_variations walker would violate the pmax
                    closewalks = [
                        idx
                        for idx in closewalks
                        if (new_num_walker_copies[idx] == 1)
                        and (
                            new_walker_weights[idx] + new_walker_weights[min_idx]
                            < self.pmax
                        )
                    ]

                    # if there are any walkers left, get the distances of
                    # the close walkers to the min walker_variations walker if that
                    # distance is less than the maximum merge distance
                    closewalks_dists = []
                    if len(closewalks) > 0:
                        closewalks_dists = [
                            (distance_matrix[min_idx][i], i)
                            for i in closewalks
                            if distance_matrix[min_idx][i] < (self.merge_dist)
                        ]

                    # if any were found set this as the closewalk
                    if len(closewalks_dists) > 0:
                        closedist, closewalk = min(closewalks_dists)
                        merge_pair = [min_idx, closewalk]

            else:
                raise ValueError("Unrecognized value for merge_alg in REVO")

            # did we find a suitable pair to merge?
            if len(merge_pair) != 0:
                min_idx = merge_pair[0]
                closewalk = merge_pair[1]

                # change new_amp
                tempsum = new_walker_weights[min_idx] + new_walker_weights[closewalk]
                new_num_walker_copies[min_idx] = new_walker_weights[min_idx] / tempsum
                new_num_walker_copies[closewalk] = (
                    new_walker_weights[closewalk] / tempsum
                )
                new_num_walker_copies[max_idx] += 1

                # re-determine variation function, and walker_variations values
                new_variation, walker_variations = self._calc_variation(
                    new_walker_weights, new_num_walker_copies, projection_list
                )

                if new_variation > variation:
                    variations.append(new_variation)

                    productive = True
                    variation = new_variation

                    # make a decision on which walker to keep
                    # (min_idx, or closewalk), equivalent to:
                    # `random.choices([closewalk, min_idx],
                    #                 weights=[new_walker_weights[closewalk], new_walker_weights[min_idx])`
                    r = rand.uniform(
                        0.0, new_walker_weights[closewalk] + new_walker_weights[min_idx]
                    )

                    # keeps closewalk and gets rid of min_idx
                    if r < new_walker_weights[closewalk]:
                        keep_idx = closewalk
                        squash_idx = min_idx

                    # keep min_idx, get rid of closewalk
                    else:
                        keep_idx = min_idx
                        squash_idx = closewalk

                    # update weight
                    new_walker_weights[keep_idx] += new_walker_weights[squash_idx]
                    new_walker_weights[squash_idx] = 0.0

                    # update new_num_walker_copies
                    new_num_walker_copies[squash_idx] = 0
                    new_num_walker_copies[keep_idx] = 1

                    # add the squash index to the merge group
                    merge_groups[keep_idx].append(squash_idx)

                    # add the indices of the walkers that were already
                    # in the merge group that was just squashed
                    merge_groups[keep_idx].extend(merge_groups[squash_idx])

                    # reset the merge group that was just squashed to empty
                    merge_groups[squash_idx] = []

                    # increase the number of clones that the cloned
                    # walker has
                    walker_clone_nums[max_idx] += 1
                    n_merges += 1

                    # new variation for starting new stage
                    new_variation, walker_variations = self._calc_variation(
                        new_walker_weights, new_num_walker_copies, projection_list
                    )
                    variations.append(new_variation)

                # if not productive
                else:
                    new_num_walker_copies[min_idx] = 1
                    new_num_walker_copies[closewalk] = 1
                    new_num_walker_copies[max_idx] -= 1

        # given we know what we want to clone to specific slots
        # (squashing other walkers) we need to determine where these
        # squashed walkers will be merged
        walker_actions = self.assign_clones(merge_groups, walker_clone_nums)

        # because there is only one step in resampling here we just
        # add another field for the step as 0 and add the walker index
        # to its record as well
        for walker_idx, walker_record in enumerate(walker_actions):
            walker_record["step_idx"] = np.array([0])
            walker_record["walker_idx"] = np.array([walker_idx])

        return walker_actions, variations[-1], walker_variations

    def _all_to_all_distance(self, projection_list):
        """Calculate the pairwise all-to-all distances between walkers.

        Parameters
        ----------
        projection_list : list of numpy arrays


        Returns
        -------
        distance_matrix : np.array(n_walkers,n_walkers)

        """
        # initialize an all-to-all matrix, with 0.0 for self distances
        n_walkers = len(projection_list)
        dist_mat = np.zeros((n_walkers, n_walkers))

        for i in range(n_walkers-1):
            for j in range(i,n_walkers):
                dist_mat[i,j] = np.sqrt(np.sum(np.square(projection_list[i] - projection_list[j])))
                dist_mat[j,i] = dist_mat[i,j]
        
        return dist_mat

    def _calc_projection_list(self, walkers):
        if self.num_proc > 1:
            pool = mulproc.Pool(self.num_proc)
            projs = pool.map(self.projector.project, [walker.state for walker in walkers])
        else:
            projs = []
            for walker in walkers:
                projs.append(self.projector.project(walker.state))
        
        return projs

    def resample(self, walkers):
        """Resamples walkers based on REVOProjectionResampler algorithm

        Parameters
        ----------
        walkers : list of walkers


        Returns
        -------
        resampled_walkers : list of resampled_walkers

        resampling_data : list of dict of str: value
            The resampling records resulting from the decisions.

        resampler_data :list of dict of str: value
            The resampler records resulting from the resampler actions.

        """

        # initialize the parameters
        num_walkers = len(walkers)
        walker_weights = [walker.weight for walker in walkers]

        # Needs to be floats to do partial amps during second variation calculations.
        num_walker_copies = np.ones(num_walkers)

        # calculate projection list
        projection_list = self._calc_projection_list(walkers)

        # calculate distance matrix
        distance_matrix = self._all_to_all_distance(projection_list)

        # determine cloning and merging actions to be performed, by
        # maximizing the variation, i.e. the Decider
        resampling_data, variation, walker_variations = self.decide(
            walker_weights, num_walker_copies, distance_matrix, projection_list
        )

        # convert the target idxs and decision_id to feature vector arrays
        for record in resampling_data:
            record["target_idxs"] = np.array(record["target_idxs"])
            record["decision_id"] = np.array([record["decision_id"]])

        # actually do the cloning and merging of the walkers
        resampled_walkers = self.DECISION.action(walkers, [resampling_data])

        # flatten the distance matrix and give the number of walkers
        # as well for the resampler data, there is just one per cycle
        resampler_data = [
            {
                "walker_projections": np.ravel(np.asarray(projection_list)),
                "walker_projection_shape": np.asarray(
                    np.asarray(projection_list).shape, dtype=int
                ),
                "walker_variations": np.ravel(np.array(walker_variations)),
                "num_walkers": np.array([len(walkers)]),
                "variation": np.array([variation]),
            }
        ]

        return resampled_walkers, resampling_data, resampler_data

class REVOProjectionResampler(REVOResampler):
    r"""Resampler implementing a modified REVO algorithm that works in a
    projection space.  The distance between walkers in the projection space
    is used to guide merging, and a sum of "single-body" terms is used
    as the variation function V.  The single-body terms are also calculated 
    using the walker projections.

    This algorithm was originally proposed here:
    https://doi.org/10.1063/5.0239713

    The objective function in that work was defined as
    .. math::
        V = \sum_{i} V_i = \sum_i \frac{1}{d^i_{\text{from_target}}}

    and here it is implemented such that any quantity can be used
    for V_i that depends solely on walker i.

    As in the original REVO, this algorithm needs the following parameters:
proximity_score
       pmin: the minimum statistical weight. REVO does not clone
       walkers with a weight less than pmin.

       pmax: The maximum statistical weight. It prevents the
       accumulation of too much weight in one walker.

       merge_dist: This is the merge-distance threshold. The distance
        between merged walkers should be less than this value.

    The resample function, called during every cycle, takes the
    ensemble of walkers and performs the follow steps:

       - Evaluates V_i for each walker
       - Decides which walkers should be merged or cloned
       - Applies the cloning and merging decisions to get the resampled walkers
       - Creates the resampling data that includes
       
           - n_walkers : the number of walkers. number of walkers is
             kept constant thought the resampling.

           - walker_variations : the Vi values for each walker

           - walker_projections : the projections for each walker

           - variation : the final value of trajectory variation (V)

    The algorithm saves the records of cloning and merging
    information in resampling data.

    Only the net clones and merges are recorded in the resampling records.

    """

    # fields that can be used for a table like representation
    RESAMPLING_RECORD_FIELDS = CloneMergeResampler.RESAMPLING_RECORD_FIELDS

    # fields for resampling data
    RESAMPLER_FIELDS = CloneMergeResampler.RESAMPLER_FIELDS + (
        "num_walkers",
        "walker_variations",
        "walker_projections",
        "variation",
    )
    RESAMPLER_SHAPES = CloneMergeResampler.RESAMPLER_SHAPES + (
        (1,),
        Ellipsis,
        Ellipsis,
        (1,),
    )
    RESAMPLER_DTYPES = CloneMergeResampler.RESAMPLER_DTYPES + (
        int,
        float,
        float,
        float,
    )

    # fields that can be used for a table like representation
    RESAMPLER_RECORD_FIELDS = CloneMergeResampler.RESAMPLER_RECORD_FIELDS + (
        "variation",
    )

    def __init__(
        self,
        merge_dist=None,
        projector=None,
        max_function=None,
        init_state=None,
        merge_alg="pairs",
        pmin=1e-12,
        pmax=0.1,
        seed=None,
        num_proc=1,
        **kwargs
    ):
        """Constructor for the REVO Property Resampler.

        Parameters
        ----------

        merge_dist : float
            The merge distance threshold. Will be compared with Euclidean
            distances between projection values, e.g.:
            np.sqrt(np.sum(np.square(p1-p2))).

        projector : object implementing Project
            The object that projects walkers into a reduced dimensional space.

        max_function : function (float, np.array) -> float
            Uses the weight and a projection for one walker (np.array) as input, returns Vi.
            The resampler will promote maximization of this quantity.

        merge_alg : string
            Indication of which algorithm is used to find pairs to merge.

            'pairs' (default) indicates that a list of all suitable pairs is generated,
            and the pair that minimizes the expected variation loss is chosen.

            'greedy' indicates that first the lowest variation walker is
            selected, and this is attempted to be merged with the closest
            suitable walker

        init_state : WalkerState object
            Used for automatically determining the state image shape.

        seed : None or int, optional
            The random seed. If None, the system (random) one will be used.

        num_proc : int, optional
            The number of processors used to calculate the walker images
            and all-to-all distances.

        """

        # call the init methods in the CloneMergeResampler
        # superclass. We set the min and max number of walkers to be
        # constant
        super(REVOResampler,self).__init__(
            pmin=pmin,
            pmax=pmax,
            min_num_walkers=Ellipsis,
            max_num_walkers=Ellipsis,
            **kwargs
        )

        assert merge_dist is not None, "Merge distance must be given."
        assert projector is not None, "Projector object must be given."
        assert max_function is not None, "Maximization function must be given"
        assert init_state is not None, "An initial state must be given."

        self.merge_dist = merge_dist
        self.merge_alg = merge_alg

        # the projector function
        self.projector = projector

        # the maximization function
        self.max_function = max_function

        # setting the random seed
        self.seed = seed
        if seed is not None:
            rand.seed(seed)

        # setting the number of processors
        self.num_proc = num_proc

    def _calc_variation(self, walker_weights, num_walker_copies, projection_list):
        """Calculates the variation value.

        Parameters
        ----------

        walker_weights : list of float
            The weights of all walkers. The sum of all weights should be 1.0.

        num_walker_copies : list of int
            The number of copies of each walker.
            0 means the walker does not exist anymore.
            1 means there is one copy of this walker.
            >1 means it will be cloned to this number of walkers.

        distance_matrix : list of arraylike of shape (num_walkers)

        Returns
        -------
        variation : float
           The calculated variation value.

        walker_variations : arraylike of shape (num_walkers)
           The Vi value of each walker.

        """

        num_walkers = len(walker_weights)

        # the value to be optimized
        variation = 0

        # the walker variation values (Vi values)
        walker_variations = np.zeros(num_walkers)

        # calculate the variation and walker variation values
        for i in range(num_walkers):
            if num_walker_copies[i] > 0:
                variation += num_walker_copies[i]*self.max_function(walker_weights[i]/num_walker_copies[i],projection_list[i])
                walker_variations[i] = self.max_function(walker_weights[i]/num_walker_copies[i],projection_list[i])

        return variation, walker_variations

    def decide(self, walker_weights, num_walker_copies, distance_matrix, projection_list):
        """Optimize the trajectory variation by making decisions for resampling.

        Parameters
        ----------

        walker_weights : list of float
            The weights of all walkers. The sum of all weights should be 1.0.

        num_walker_copies : list of int
            The number of copies of each walker.
            0 means the walker is not exists anymore.
            1 means there is one of the this walker.
            >1 means it should be cloned to this number of walkers.

        distance_matrix : list of arraylike of shape (num_walkers)

        Returns
        -------
        variation : float
            The optimized value of the trajectory variation.

        resampling_data : list of dict of str: value
            The resampling records resulting from the decisions.

        """
        num_walkers = len(walker_weights)

        variations = []
        merge_groups = [[] for i in range(num_walkers)]
        walker_clone_nums = [0 for i in range(num_walkers)]

        # make copy of walkers properties
        new_walker_weights = walker_weights.copy()
        new_num_walker_copies = num_walker_copies.copy()

        # calculate the initial variation which will be optimized
        variation, walker_variations = self._calc_variation(
            walker_weights, new_num_walker_copies, projection_list
        )
        variations.append(variation)

        # maximize the variance through cloning and merging
        logger.info("Starting variance optimization: {}".format(variation))

        productive = True
        while productive:
            productive = False
            # find min and max walker_variationss, alter new_amp

            # initialize to None, we may not find one of each
            min_idx = None
            max_idx = None

            # selects a walker with minimum walker_variations and a walker with
            # maximum walker_variations walker (distance to other walkers) will be
            # tagged for cloning (stored in maxwind), except if it is
            # already a keep merge target
            max_tups = []
            for i, value in enumerate(walker_variations):
                # 1. must have an amp >=1 which gives the number of clones to be made of it
                # 2. clones for the given amplitude must not be smaller than the minimum probability
                # 3. must not already be a keep merge target
                if (
                    (new_num_walker_copies[i] >= 1)
                    and (
                        new_walker_weights[i] / (new_num_walker_copies[i] + 1)
                        > self.pmin
                    )
                    and (len(merge_groups[i]) == 0)
                ):
                    max_tups.append((value, i))

            if len(max_tups) > 0:
                max_value, max_idx = max(max_tups)

            merge_pair = []
            if self.merge_alg == "pairs":
                pot_merge_pairs = self._find_eligible_merge_pairs(
                    new_walker_weights, distance_matrix, max_idx, new_num_walker_copies
                )
                merge_pair = self._calc_variation_loss(
                    walker_variations, new_walker_weights, pot_merge_pairs
                )
            elif self.merge_alg == "greedy":
                # walker with the lowest walker_variations (distance to other walkers)
                # will be tagged for merging (stored in min_idx)
                min_tups = [
                    (value, i)
                    for i, value in enumerate(walker_variations)
                    if new_num_walker_copies[i] == 1
                    and (new_walker_weights[i] < self.pmax)
                ]

                if len(min_tups) > 0:
                    min_value, min_idx = min(min_tups)

                # does min_idx have an eligible merging partner?
                closewalk = None
                condition_list = np.array([i is not None for i in [min_idx, max_idx]])
                if condition_list.all() and min_idx != max_idx:
                    # get the walkers that aren't the minimum and the max
                    # walker_variations walkers, as candidates for merging
                    closewalks = set(range(num_walkers)).difference([min_idx, max_idx])

                    # remove those walkers that if they were merged with
                    # the min walker_variations walker would violate the pmax
                    closewalks = [
                        idx
                        for idx in closewalks
                        if (new_num_walker_copies[idx] == 1)
                        and (
                            new_walker_weights[idx] + new_walker_weights[min_idx]
                            < self.pmax
                        )
                    ]

                    # if there are any walkers left, get the distances of
                    # the close walkers to the min walker_variations walker if that
                    # distance is less than the maximum merge distance
                    if len(closewalks) > 0:
                        closewalks_dists = [
                            (distance_matrix[min_idx][i], i)
                            for i in closewalks
                            if distance_matrix[min_idx][i] < (self.merge_dist)
                        ]

                    # if any were found set this as the closewalk
                    if len(closewalks_dists) > 0:
                        closedist, closewalk = min(closewalks_dists)
                        merge_pair = [min_idx, closewalk]

            else:
                raise ValueError("Unrecognized value for merge_alg in REVO")

            # did we find a suitable pair to merge?
            if len(merge_pair) != 0:
                min_idx = merge_pair[0]
                closewalk = merge_pair[1]

                # change new_amp
                tempsum = new_walker_weights[min_idx] + new_walker_weights[closewalk]
                new_num_walker_copies[min_idx] = new_walker_weights[min_idx] / tempsum
                new_num_walker_copies[closewalk] = (
                    new_walker_weights[closewalk] / tempsum
                )
                new_num_walker_copies[max_idx] += 1

                # re-determine variation function, and walker_variations values
                new_variation, walker_variations = self._calc_variation(
                    new_walker_weights, new_num_walker_copies, projection_list
                )

                if new_variation > variation:
                    variations.append(new_variation)

                    logger.info("Variance move to {} accepted".format(new_variation))

                    productive = True
                    variation = new_variation

                    # make a decision on which walker to keep
                    # (min_idx, or closewalk), equivalent to:
                    # `random.choices([closewalk, min_idx],
                    #                 weights=[new_walker_weights[closewalk], new_walker_weights[min_idx])`
                    r = rand.uniform(
                        0.0, new_walker_weights[closewalk] + new_walker_weights[min_idx]
                    )

                    # keeps closewalk and gets rid of min_idx
                    if r < new_walker_weights[closewalk]:
                        keep_idx = closewalk
                        squash_idx = min_idx

                    # keep min_idx, get rid of closewalk
                    else:
                        keep_idx = min_idx
                        squash_idx = closewalk

                    # update weight
                    new_walker_weights[keep_idx] += new_walker_weights[squash_idx]
                    new_walker_weights[squash_idx] = 0.0

                    # update new_num_walker_copies
                    new_num_walker_copies[squash_idx] = 0
                    new_num_walker_copies[keep_idx] = 1

                    # add the squash index to the merge group
                    merge_groups[keep_idx].append(squash_idx)

                    # add the indices of the walkers that were already
                    # in the merge group that was just squashed
                    merge_groups[keep_idx].extend(merge_groups[squash_idx])

                    # reset the merge group that was just squashed to empty
                    merge_groups[squash_idx] = []

                    # increase the number of clones that the cloned
                    # walker has
                    walker_clone_nums[max_idx] += 1

                    # new variation for starting new stage
                    new_variation, walker_variations = self._calc_variation(
                        new_walker_weights, new_num_walker_copies, projection_list
                    )
                    variations.append(new_variation)

                    logger.info("variance after selection: {}".format(new_variation))

                # if not productive
                else:
                    new_num_walker_copies[min_idx] = 1
                    new_num_walker_copies[closewalk] = 1
                    new_num_walker_copies[max_idx] -= 1

        # given we know what we want to clone to specific slots
        # (squashing other walkers) we need to determine where these
        # squashed walkers will be merged
        walker_actions = self.assign_clones(merge_groups, walker_clone_nums)

        # because there is only one step in resampling here we just
        # add another field for the step as 0 and add the walker index
        # to its record as well
        for walker_idx, walker_record in enumerate(walker_actions):
            walker_record["step_idx"] = np.array([0])
            walker_record["walker_idx"] = np.array([walker_idx])

        return walker_actions, variations[-1], walker_variations

    def _all_to_all_distance(self, projection_list):
        """Calculate the pairwise all-to-all distances between walkers.

        Parameters
        ----------
        projection_list : list of numpy arrays


        Returns
        -------
        distance_matrix : np.array(n_walkers,n_walkers)

        """
        # initialize an all-to-all matrix, with 0.0 for self distances
        n_walkers = len(projection_list)
        dist_mat = np.zeros((n_walkers, n_walkers))

        for i in range(n_walkers-1):
            for j in range(i,n_walkers):
                dist_mat[i,j] = np.sqrt(np.sum(np.square(projection_list[i] - projection_list[j])))
                dist_mat[j,i] = dist_mat[i,j]
        
        return dist_mat

    def _calc_projection_list(self, walkers):
        if self.num_proc > 1:
            pool = mulproc.Pool(self.num_proc)
            projs = pool.map(self.projector.project, [walker.state for walker in walkers])
        else:
            projs = []
            for walker in walkers:
                projs.append(self.projector.project(walker.state))
        
        return projs

    def resample(self, walkers):
        """Resamples walkers based on REVOProjectionResampler algorithm

        Parameters
        ----------
        walkers : list of walkers


        Returns
        -------
        resampled_walkers : list of resampled_walkers

        resampling_data : list of dict of str: value
            The resampling records resulting from the decisions.

        resampler_data :list of dict of str: value
            The resampler records resulting from the resampler actions.

        """

        # initialize the parameters
        num_walkers = len(walkers)
        walker_weights = [walker.weight for walker in walkers]

        # Needs to be floats to do partial amps during second variation calculations.
        num_walker_copies = np.ones(num_walkers)

        # calculate projection list
        projection_list = self._calc_projection_list(walkers)

        # calculate distance matrix
        distance_matrix = self._all_to_all_distance(projection_list)

        # determine cloning and merging actions to be performed, by
        # maximizing the variation, i.e. the Decider
        resampling_data, variation, walker_variations = self.decide(
            walker_weights, num_walker_copies, distance_matrix, projection_list
        )

        # convert the target idxs and decision_id to feature vector arrays
        for record in resampling_data:
            record["target_idxs"] = np.array(record["target_idxs"])
            record["decision_id"] = np.array([record["decision_id"]])

        # actually do the cloning and merging of the walkers
        resampled_walkers = self.DECISION.action(walkers, [resampling_data])

        # flatten the distance matrix and give the number of walkers
        # as well for the resampler data, there is just one per cycle
        resampler_data = [
            {
                "walker_projections": np.ravel(np.array(projection_list)),
                "walker_variations": np.ravel(np.array(walker_variations)),
                "num_walkers": np.array([len(walkers)]),
                "variation": np.array([variation]),
            }
        ]

        return resampled_walkers, resampling_data, resampler_data


class tICAREVOResampler(REVOResampler):
    r"""REVOResampler variant that stores tICA/projector values.

    This class behaves like the standard REVOResampler, but additionally
    stores the projector values returned by the distance metric for each
    walker at every cycle.

    Intended use:
        - distance should be a ProjectorDistance-like object
        - ProjectorDistance.image(state) should return projector.project(state)
        - projector.project(state) may return any consistent numeric shape,
          e.g. (ntica,) or (1, ntica)

    The projector values are stored without squeezing or reshaping the
    per-walker tICA projection. They are only flattened for HDF5 storage,
    and the original stacked shape is stored in walker_projection_shape.
    """

    # Same resampling records as regular REVO
    RESAMPLING_FIELDS = REVOResampler.RESAMPLING_FIELDS
    RESAMPLING_SHAPES = REVOResampler.RESAMPLING_SHAPES
    RESAMPLING_DTYPES = REVOResampler.RESAMPLING_DTYPES
    RESAMPLING_RECORD_FIELDS = REVOResampler.RESAMPLING_RECORD_FIELDS

    # Add walker_projections and walker_projection_shape to resampler records
    RESAMPLER_FIELDS = CloneMergeResampler.RESAMPLER_FIELDS + (
        "num_walkers",
        "distance_matrix",
        "walker_projections",
        "walker_projection_shape",
        "variation",
    )

    RESAMPLER_SHAPES = CloneMergeResampler.RESAMPLER_SHAPES + (
        (1,),
        Ellipsis,
        Ellipsis,
        Ellipsis,
        (1,),
    )

    RESAMPLER_DTYPES = CloneMergeResampler.RESAMPLER_DTYPES + (
        int,
        float,
        float,
        int,
        float,
    )

    RESAMPLER_RECORD_FIELDS = CloneMergeResampler.RESAMPLER_RECORD_FIELDS + (
        "variation",
    )

    def resample(self, walkers):
        """Resamples walkers based on REVO and stores projector values.

        Returns
        -------
        resampled_walkers : list
            The walkers after clone/merge decisions are applied.

        resampling_data : list of dict
            Clone/merge decision records.

        resampler_data : list of dict
            Per-cycle resampler records, including:
                - distance_matrix
                - walker_projections
                - walker_projection_shape
                - num_walkers
                - variation
        """

        # initialize the parameters
        num_walkers = len(walkers)
        walker_weights = [walker.weight for walker in walkers]

        # Needs to be floats to do partial amps during variation calculations.
        num_walker_copies = np.ones(num_walkers)

        # Calculate distance matrix.
        #
        # Important:
        # For ProjectorDistance, `images` are the projector values.
        # We do not change their dimensions here.
        distance_matrix, images = self._all_to_all_distance(walkers)

        logger.info("distance_matrix")
        logger.info("\n{}".format(str(np.array(distance_matrix))))

        # Determine cloning and merging actions by maximizing REVO variation.
        resampling_data, variation = self.decide(
            walker_weights,
            num_walker_copies,
            distance_matrix,
        )

        # Convert target_idxs and decision_id to feature-vector arrays.
        for record in resampling_data:
            record["target_idxs"] = np.array(record["target_idxs"])
            record["decision_id"] = np.array([record["decision_id"]])

        # Actually do the cloning and merging of the walkers.
        resampled_walkers = self.DECISION.action(walkers, [resampling_data])

        # Store projector values.
        #
        # This preserves the stacked shape of the projector outputs.
        # Example:
        #   If each walker projection is shape (ntica,),
        #   projection_array.shape == (n_walkers, ntica)
        #
        #   If each walker projection is shape (1, ntica),
        #   projection_array.shape == (n_walkers, 1, ntica)
        #
        # We flatten only for HDF5 storage and save the original shape.
        try:
            projection_array = np.asarray(images, dtype=float)
        except ValueError as err:
            raise ValueError(
                "Could not convert projector images to a regular numeric array. "
                "This usually means different walkers returned projections with "
                "different shapes. For HDF5 storage, all walker projector outputs "
                "must have the same shape."
            ) from err

        projection_shape = np.asarray(projection_array.shape, dtype=int)

        resampler_data = [
            {
                "distance_matrix": np.ravel(np.asarray(distance_matrix, dtype=float)),
                "walker_projections": np.ravel(projection_array),
                "walker_projection_shape": projection_shape,
                "num_walkers": np.array([num_walkers]),
                "variation": np.array([variation]),
            }
        ]

        return resampled_walkers, resampling_data, resampler_data
