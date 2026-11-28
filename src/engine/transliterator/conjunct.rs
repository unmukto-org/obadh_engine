use crate::definitions::{consonant_value, diacritics::HASANT};

use super::Transliterator;

impl Transliterator {
    pub(super) fn append_reph_prefix(output: &mut String) {
        output.push('র');
        output.push_str(HASANT);
    }

    fn conjunct_component(&self, part: &str) -> Option<&'static str> {
        match part {
            // Reph-ya loanword form র‍্য. The joiner is ZWJ (U+200D), the
            // Unicode-prescribed encoding for this form (র‍্যাব, র‍্যান্ডম),
            // distinct from reph-ya র্য and the র + য় glide রয়.
            "rZ" => Some("র\u{200D}"),
            "y" | "Y" => Some("য"),
            "w" => Some("ব"),
            _ => consonant_value(part),
        }
    }

    pub(super) fn append_conjunct_parts(&self, output: &mut String, parts: &[&str]) -> bool {
        let checkpoint = output.len();
        if self.append_conjunct_parts_unchecked(output, parts) {
            true
        } else {
            output.truncate(checkpoint);
            false
        }
    }

    fn append_conjunct_parts_unchecked(&self, output: &mut String, parts: &[&str]) -> bool {
        if parts.len() < 2 {
            return false;
        }

        if let Some(mapped) = self.conjuncts.create_conjunct_from_parts(parts) {
            output.push_str(mapped);
            return true;
        }

        if parts.first() == Some(&"rr") {
            Self::append_reph_prefix(output);
            // Reph over a single consonant that is not a listed `rr` + X key
            // (`rr,,Z` → র্য, `rr,,nga` → র্ঙা): render the consonant directly.
            if let [single] = &parts[1..] {
                let Some(component) = self.conjunct_component(single) else {
                    return false;
                };
                output.push_str(component);
                return true;
            }
            return self.append_conjunct_parts_unchecked(output, &parts[1..]);
        }

        // Not one listed conjunct: a productive ya-phola, or a chain typed with
        // explicit hasants. Take the longest listed conjunct at each step so a
        // cluster keeps its listed form (ৎস + ্য, জ্ঞ + ্ল, ক্ষ্ণ + ্য) instead of
        // being re-joined letter by letter.
        let longest = self.conjuncts.max_conjunct_parts();
        let mut rest = parts;
        while let Some(first) = rest.first() {
            let mut taken = 1;
            let mut listed = None;
            for length in (2..=rest.len().min(longest)).rev() {
                if let Some(mapped) = self.conjuncts.create_conjunct_from_parts(&rest[..length]) {
                    listed = Some(mapped);
                    taken = length;
                    break;
                }
            }
            match listed.or_else(|| self.conjunct_component(first)) {
                Some(text) => output.push_str(text),
                None => return false,
            }
            rest = &rest[taken..];
            if !rest.is_empty() {
                output.push_str(HASANT);
            }
        }

        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn append_conjunct_parts_rolls_back_invalid_parts() {
        let transliterator = Transliterator::new();
        let mut output = String::from("আগে");

        assert!(!transliterator.append_conjunct_parts(&mut output, &["rr", "not-a-part"]));
        assert_eq!(output, "আগে");
    }
}
