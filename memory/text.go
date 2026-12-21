package memory

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

var stopwords = map[string]struct{}{}

func init() {
	for _, w := range strings.Fields("the a an of is are was were to in on at for and or what who where when which do does did i you he she it we they my your his her with from by about how why") {
		stopwords[w] = struct{}{}
	}
}

// Normalize lower-cases s, turns every run of non-letter, non-digit runes into one space, and trims.
func Normalize(s string) string {
	var b strings.Builder
	space := true // drops leading separators
	for _, r := range s {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			b.WriteRune(unicode.ToLower(r))
			space = false
		} else if !space {
			b.WriteByte(' ')
			space = true
		}
	}
	return strings.TrimSuffix(b.String(), " ")
}

// Tokenize returns the normalised words of s, without one-character words.
func Tokenize(s string) []string {
	fields := strings.Fields(Normalize(s))
	out := make([]string, 0, len(fields))
	for _, f := range fields {
		if utf8.RuneCountInString(f) > 1 {
			out = append(out, f)
		}
	}
	return out
}

// TokenizeNoStop is Tokenize without English stopwords.
func TokenizeNoStop(s string) []string {
	toks := Tokenize(s)
	out := make([]string, 0, len(toks))
	for _, t := range toks {
		if _, ok := stopwords[t]; !ok {
			out = append(out, t)
		}
	}
	return out
}
