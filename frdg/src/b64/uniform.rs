use super::engine::{self, RandomState};
use crate::error::ParamError;

pub fn uniform_fill(out:&mut[u64], min:u64, max:u64, state:&mut RandomState) -> Result<(), ParamError> {
    if min > max {
        return Err(ParamError::EmptyRange);
    }

    let span = max - min;

    if span == u64::MAX {
        for x in out.iter_mut() {
            *x = engine::next_b64(state);
        }
        return Ok(());
    }

    let range = span + 1;

    for x in out.iter_mut() {
        *x = min + bounded(range, state);
    }

    Ok(())
}

#[inline]
fn bounded(range:u64, state: &mut RandomState) -> u64 {
    let mut m = (engine::next_b64(state) as u128) * (range as u128);

    if (m as u64) < range {
        m = reject(range, m, state);
    }

    (m >> 64) as u64
}

#[cold]
#[inline(never)]
fn reject(range: u64, mut m:u128, state:&mut RandomState) -> u128 {
    let t = range.wrapping_neg() % range;

    while (m as u64) < t {
        m = (engine::next_b64(state) as u128) * (range as u128);
    }

    m
}