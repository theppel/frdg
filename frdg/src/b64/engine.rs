/// A state that gets passes between functions as a mutable reference to continue generating random numbers
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RandomState {
    /// The actual state used for generating new numbers
    state:[u64; 4]
}

impl RandomState {
    /// Initialises the state to be used for 64bit random distribution generators
    /// The state is an array of 4 64-bit unsigned integers
    /// 
    /// # Examples:
    /// ```
    /// use frdg::b64::engine::RandomState;
    /// 
    /// let state = RandomState::from_seed(42);
    /// ```
    pub fn from_seed(seed:u64) -> RandomState {
        // initialise a state
        let mut state:[u64; 4] = [0u64; 4];
        // initialise a second seed that is changed and passed through each iteration of splitmix64 to generate the state
        let mut masked_seed = seed;

        // iterate through state
        for slot in state.iter_mut() {
            (*slot, masked_seed) = splitmix64(masked_seed);
        }

        // return a RandomState instance
        RandomState {
            state
        }
    }

    /// Initialises a 'RandomState' from a state - an array of u64 with length 4
    /// 
    /// # Panics:
    /// Panics if all 4 elements of the array are 0
    /// 
    /// # Examples:
    /// 
    /// ```
    /// use frdg::b64::engine::RandomState;
    /// 
    /// // equivalent to using a seed of 42
    /// let a = RandomState::from_state([13679457532755275413, 2949826092126892291, 5139283748462763858, 6349198060258255764]);
    /// let b = RandomState::from_seed(42);
    /// 
    /// assert_eq!(a, b);
    /// ```
    /// 
    /// ```should_panic
    /// use frdg::b64::engine::RandomState;
    /// 
    /// // function will panic if all items in the array are 0
    /// RandomState::from_state([0, 0, 0, 0]);
    /// ```
    pub fn from_state(state: [u64; 4]) -> RandomState {
        // check that state is not all 0 and panic if it is
        if state == [0, 0, 0, 0] { panic!("State must not all be 0") };

        // returns a random state
        RandomState{
            state
        }
    }
}

// constants for splitmix64
const MIX1:u64 = 0xBF58476D1CE4E5B9;
const MIX2:u64 = 0x94D049BB133111EB;
const GAMMA:u64 = 0x9E3779B97F4A7C15;

// helper function to initialise the state
// takes in a masked seed, and returns the next value in the state, and a seed to use to generate the next value in the state
fn splitmix64(state: u64) -> (u64, u64) {
    // initialise a final state and clone
    let final_state = state.wrapping_add(GAMMA);
    let mut z = final_state;

    // manipulate the next state, using wrapping_mul for overflows
    z = MIX1.wrapping_mul(z ^ (z >> 30));
    z = MIX2.wrapping_mul(z ^ (z >> 27));

    // return the next value in the state, and a seed to generate the next
    (z ^ (z >> 31), final_state)
}

/// Given a mutable reference to a state, returns the next u64 from the generator
/// 
/// # Examples:
/// 
/// ```
/// use frdg::b64::engine::{RandomState, next_b64};
/// 
/// let mut state = RandomState::from_seed(42);
/// 
/// let first = next_b64(&mut state);
/// let second = next_b64(&mut state);
/// 
/// assert_ne!(first, second);
/// ```
#[inline]
pub fn next_b64 (state: &mut RandomState) -> u64 {
    // get the result
    let result = state.state[0]
        .wrapping_add(state.state[3])
        .rotate_left(23)
        .wrapping_add(state.state[0]);

    // change the state
    let t = state.state[1] << 17;
    state.state[2] ^= state.state[0];
    state.state[3] ^= state.state[1];
    state.state[1] ^= state.state[2];
    state.state[0] ^= state.state[3];
    state.state[2] ^= t;
    state.state[3] = state.state[3].rotate_left(45);

    // return the result
    result
}

/// Advances the state as if `next_b64` had been called 2^128 times
///
/// This allows a single generator to be split into non-overlapping subsequences
/// by jumping ahead between them.
///
/// # Examples:
///
/// ```
/// use frdg::b64::engine::{RandomState, jump, next_b64};
///
/// let mut state = RandomState::from_seed(42);
/// let mut jumped = state.clone();
///
/// jump(&mut jumped);
///
/// assert_ne!(state, jumped);
/// assert!(next_b64(&mut state) != next_b64(&mut jumped));
/// ```
pub fn jump (state:&mut RandomState) {
    // polynomial used by the reference xoshiro256++ jump function
    const JUMP:[u64; 4] = [
        0x180ec6d33cfd0aba,
        0xd5a61266f0c9392c,
        0xa9582618e03fc9aa,
        0x39abdc4529b1661c
    ];

    // keep the intermediate state in a local so the original is only updated once
    let mut local = state.clone();
    let mut jumped = [0u64; 4];

    for word in JUMP {
        for bit in 0..64 {
            if word & (1u64 << bit) != 0 {
                jumped[0] ^= local.state[0];
                jumped[1] ^= local.state[1];
                jumped[2] ^= local.state[2];
                jumped[3] ^= local.state[3];
            }
            next_b64(&mut local);
        }
    }

    state.state = jumped;
}

/// Returns a vector of u64 with no minimum or maximum
/// 
/// **Note 1**: If you want to have a range, or get a different type, use frdg::b64::uniform::uniform::<T>()
/// **Note 2**: If you want to do anything with the values generates, it will almost always be faster to use frdg::b64::engine::next()
/// 
/// # Examples:
/// 
/// ```
/// use frdg::b64::engine::{RandomState, random};
/// 
/// let mut state = RandomState::from_seed(42);
/// 
/// let rand1 = random(10, &mut state);
/// let rand2 = random(10, &mut state);
/// 
/// assert_eq!(rand1.len(), 10);
/// assert_ne!(rand1, rand2);
/// 
/// // This function is reproducible - using the same seed will result in the same output
/// let mut repeat = RandomState::from_seed(42);
/// 
/// let rand3 = random(10, &mut repeat);
/// 
/// assert_eq!(rand1, rand3);
/// ```
pub fn random (n:usize, state:&mut RandomState) -> Vec<u64> {
    // reserve the exact capacity, then push each value once
    let mut out = Vec::with_capacity(n);
    let mut local = state.clone();
    for _ in 0..n {
        out.push(next_b64(&mut local));
    }
    *state = local;
    out
}

/// A faster running version of `frdg::b64::engine::random()` (due to allocating nothing and reusing buffer)
/// 
/// # Examples
/// 
/// ```
/// use frdg::b64::engine::{RandomState, random_fill};
/// 
/// // initialise the state
/// let mut state = RandomState::from_state([1, 2, 3, 4]);
/// // set up 2 output buffers
/// let mut buff1 = vec![0u64; 100];
/// let mut buff2 = vec![0u64; 100];
/// 
/// random_fill(&mut buff1, &mut state);
/// random_fill(&mut buff2, &mut state);
/// 
/// assert_ne!(buff1, buff2);
/// 
/// // also accepts an array and slices of arrays
/// let mut buff_array = [0u64; 100];
/// 
/// random_fill(&mut buff_array, &mut state);
/// random_fill(&mut buff_array[10..20], &mut state);
/// ```
pub fn random_fill (out:&mut [u64], state:&mut RandomState) {
    // iterate through the output and fill with random u64s
    for x in out.iter_mut() {
        *x = next_b64(state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_42_state() {
        let state = RandomState::from_seed(42);
        assert_eq!(state.state, [13679457532755275413, 2949826092126892291,
                            5139283748462763858, 6349198060258255764]);
    }

    #[test]
    fn random_matches_random_fill() {
        let mut a = RandomState::from_seed(7);
        let values = random(256, &mut a);

        let mut b = RandomState::from_seed(7);
        let mut buffer = [0u64; 256];
        random_fill(&mut buffer, &mut b);

        assert_eq!(values, buffer);
        assert_eq!(a, b);
    }

    #[test]
    fn jump_matches_reference() {
        let mut state = RandomState::from_seed(42);
        jump(&mut state);

        assert_eq!(state.state, [
            9328193999328548533,
            7232381093710323886,
            17615662993374980140,
            2563666913258560417
        ]);

        assert_eq!(random(4, &mut state), [
            13886555598616206053,
            6751983904886340403,
            635420893945114766,
            15945997345469317965
        ]);
    }
}
