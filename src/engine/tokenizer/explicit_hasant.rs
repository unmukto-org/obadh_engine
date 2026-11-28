use crate::definitions::conjuncts::ConjunctDefinitions;

use super::{
    conjunct_runs::longest_conjunct_prefix_in_range,
    parts::{extended_is_valid, BorrowedParts},
    PhoneticUnit, PhoneticUnitType,
};

struct ExplicitHasantChain {
    end: usize,
    text: String,
    position: usize,
}

pub(super) fn collapse_explicit_hasant_chains(
    units: &mut Vec<PhoneticUnit>,
    conjunct_defs: &ConjunctDefinitions,
) {
    let Some(first_match) = first_explicit_hasant_chain(units, conjunct_defs) else {
        return;
    };

    let mut read = first_match;
    let mut write = first_match;

    while read < units.len() {
        // A hasant typed after an implicit cluster continues that cluster
        // (`kr,,y` is ক্র + ্য, `kk,,k` is ক্ক + ্ক), so the chain starts at the
        // cluster's first consonant, not at the consonant next to the hasant.
        let start = implicit_cluster_start_before_hasant(units, read, conjunct_defs);
        while read < start {
            super::move_unit(units, read, write);
            read += 1;
            write += 1;
        }
        let mut cluster_end = read + 1;
        if units[read].unit_type == PhoneticUnitType::Consonant {
            while cluster_end < units.len()
                && units[cluster_end].unit_type == PhoneticUnitType::Consonant
            {
                cluster_end += 1;
            }
        }
        let mut chain = None;
        if cluster_end - read >= 2 {
            chain = explicit_hasant_chain_at(units, read, cluster_end, conjunct_defs);
            if chain.is_none() {
                // The cluster cannot take what follows the hasant. Leave it to
                // the conjunct pass and let its last consonant try alone.
                while read + 1 < cluster_end {
                    super::move_unit(units, read, write);
                    read += 1;
                    write += 1;
                }
            }
        }
        let chain =
            chain.or_else(|| explicit_hasant_chain_at(units, read, read + 1, conjunct_defs));
        if let Some(chain) = chain {
            units[write] = PhoneticUnit {
                text: chain.text,
                unit_type: PhoneticUnitType::Conjunct,
                position: chain.position,
            };
            read = chain.end;
            write += 1;
            continue;
        }

        super::move_unit(units, read, write);
        read += 1;
        write += 1;
    }

    units.truncate(write);
}

/// First unit the collapse has to look at: the start of the consonant run
/// before the first hasant that has something after it.
fn first_explicit_hasant_chain(
    units: &[PhoneticUnit],
    _conjunct_defs: &ConjunctDefinitions,
) -> Option<usize> {
    let hasant = (1..units.len().saturating_sub(1))
        .find(|&index| units[index].unit_type == PhoneticUnitType::ConsonantWithHasant)?;
    let mut start = hasant - 1;
    while start > 0 && units[start - 1].unit_type == PhoneticUnitType::Consonant {
        start -= 1;
    }
    Some(start)
}

/// When `index` begins a run of plain consonants that a hasant follows, return
/// where the run's last implicit conjunct starts, using the same greedy
/// longest match as the conjunct pass. Units before it are settled clusters.
/// Returns `index` when there is nothing to skip.
fn implicit_cluster_start_before_hasant(
    units: &[PhoneticUnit],
    index: usize,
    conjunct_defs: &ConjunctDefinitions,
) -> usize {
    let mut run_end = index;
    while run_end < units.len() && units[run_end].unit_type == PhoneticUnitType::Consonant {
        run_end += 1;
    }
    if run_end - index < 2
        || units
            .get(run_end)
            .is_none_or(|unit| unit.unit_type != PhoneticUnitType::ConsonantWithHasant)
    {
        return index;
    }

    let mut segment = index;
    loop {
        let length =
            longest_conjunct_prefix_in_range(units, segment, run_end, conjunct_defs).unwrap_or(1);
        if segment + length >= run_end {
            return segment;
        }
        segment += length;
    }
}

/// A chain whose start is the units `[index, start_end)` and whose first
/// hasant is the unit at `start_end`.
fn explicit_hasant_chain_at(
    units: &[PhoneticUnit],
    index: usize,
    start_end: usize,
    conjunct_defs: &ConjunctDefinitions,
) -> Option<ExplicitHasantChain> {
    if start_end + 1 >= units.len()
        || units[start_end].unit_type != PhoneticUnitType::ConsonantWithHasant
    {
        return None;
    }

    let mut parts = explicit_hasant_chain_start_parts(&units[index])?;
    for unit in &units[index + 1..start_end] {
        parts.push(unit.text.as_str());
    }
    let position = units[index].position;
    let mut next = start_end;
    let mut consumed_hasant = false;

    while next < units.len() && units[next].unit_type == PhoneticUnitType::ConsonantWithHasant {
        if next + 1 >= units.len() {
            break;
        }

        if let Some(part) =
            explicit_hasant_chain_next_part(parts.as_slice(), &units[next + 1], conjunct_defs)
        {
            parts.push(part);
            consumed_hasant = true;
            next += 2;
        } else {
            break;
        }
    }

    if consumed_hasant
        && parts.len() >= 2
        && explicit_hasant_chain_is_renderable(parts.as_slice(), conjunct_defs)
    {
        return Some(ExplicitHasantChain {
            end: next,
            text: join_explicit_hasant_parts(parts.as_slice()),
            position,
        });
    }

    None
}

fn join_explicit_hasant_parts(parts: &[&str]) -> String {
    let separator_len = ",,".len() * parts.len().saturating_sub(1);
    let mut text =
        String::with_capacity(parts.iter().map(|part| part.len()).sum::<usize>() + separator_len);

    for (index, part) in parts.iter().enumerate() {
        if index > 0 {
            text.push_str(",,");
        }
        text.push_str(part);
    }

    text
}

fn explicit_hasant_chain_start_parts(unit: &PhoneticUnit) -> Option<BorrowedParts<'_>> {
    match unit.unit_type {
        PhoneticUnitType::Consonant => Some(BorrowedParts::from_one(unit.text.as_str())),
        // A foreign-letter alias arrives as a ready conjunct (`x` is `k,,s`).
        PhoneticUnitType::Conjunct => {
            let mut parts = BorrowedParts::new();
            for part in unit.text.split(",,") {
                parts.push(part);
            }
            Some(parts)
        }
        PhoneticUnitType::RephOverConsonant => {
            let base = super::reph_base_part(unit)?;
            Some(BorrowedParts::from_two("rr", base))
        }
        PhoneticUnitType::SpecialForm if unit.text == "rr" => Some(BorrowedParts::from_one("rr")),
        _ => None,
    }
}

fn explicit_hasant_chain_next_part<'a>(
    parts: &[&str],
    unit: &'a PhoneticUnit,
    conjunct_defs: &ConjunctDefinitions,
) -> Option<&'a str> {
    match unit.unit_type {
        PhoneticUnitType::Consonant if is_explicit_phola_marker(&unit.text) => {
            if extended_is_valid(parts, &unit.text, conjunct_defs) {
                Some(unit.text.as_str())
            } else {
                None
            }
        }
        PhoneticUnitType::Consonant => Some(unit.text.as_str()),
        PhoneticUnitType::Unknown if unit.text == "w" => {
            if extended_is_valid(parts, "w", conjunct_defs) {
                Some("w")
            } else {
                None
            }
        }
        _ => None,
    }
}

fn explicit_hasant_chain_is_renderable(
    parts: &[&str],
    conjunct_defs: &ConjunctDefinitions,
) -> bool {
    if !parts.iter().any(|part| is_explicit_phola_marker(part)) {
        return true;
    }

    conjunct_defs.can_form_conjunct_from_parts(parts)
}

fn is_explicit_phola_marker(part: &str) -> bool {
    matches!(part, "w" | "y" | "Y")
}
