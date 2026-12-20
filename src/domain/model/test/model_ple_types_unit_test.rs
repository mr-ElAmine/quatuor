use crate::domain::model::model_ple_types::Ple;
use crate::domain::model::model_ple_types::PleHash;

const EOS: u32 = 9;

/// Trigrams over two heads each: 4 table rows per token.
fn ple() -> Ple {
    Ple::new(1, 3, 2, 4, 8, EOS, PleHash::new(vec![3, 5, 7], vec![0, 100, 200, 300], vec![11, 13, 17, 19]))
}

/// V1's `ple_rows`: each n-gram hashed from scratch, the context cut at the start or at an end-of-sequence token.
fn from_scratch(tokens: &[u32], pos: usize) -> Vec<usize> {
    let (multipliers, offsets, sizes) = ([3u64, 5, 7], [0u64, 100, 200, 300], [11u64, 13, 17, 19]);
    let mut context = [u64::from(tokens[pos]); 3];
    let mut cut = false;
    for back in 1..3 {
        let previous = if cut || pos < back { None } else { Some(u64::from(tokens[pos - back])) };
        cut = cut || previous.is_none() || previous == Some(u64::from(EOS));
        context[back] = if cut { u64::from(EOS) } else { previous.unwrap_or(u64::from(EOS)) };
    }
    let mut rows = vec![0; 4];
    for n in 2..=3 {
        let mixed = (0..n).fold(0u64, |mixed, j| mixed ^ context[j].wrapping_mul(multipliers[j]));
        for head in (n - 2) * 2..(n - 1) * 2 {
            rows[head] = (mixed % sizes[head] + offsets[head]) as usize;
        }
    }
    rows
}

#[test]
fn the_rows_of_a_token_follow_its_n_grams() {
    let tokens = [1, 2, EOS, 4, 5, 6];
    let mut rows = [0; 4];
    ple().rows(&tokens, 1, &mut rows);
    assert_eq!(rows, [3, 103, 209, 303]);
    ple().rows(&tokens, 3, &mut rows);
    assert_eq!(rows, [0, 107, 213, 311]);
}

#[test]
fn the_built_up_hash_equals_v1_s_hash_from_scratch() {
    let tokens = [7, EOS, 3, 1_000_000, 2, EOS, EOS, 8];
    let mut rows = [0; 4];
    for pos in 0..tokens.len() {
        ple().rows(&tokens, pos, &mut rows);
        assert_eq!(rows.to_vec(), from_scratch(&tokens, pos), "position {pos}");
    }
    assert_eq!((ple().heads(), ple().layer(), ple().ngram(), ple().conv_kernel(), ple().head()), (4, 1, 3, 4, 8));
}
