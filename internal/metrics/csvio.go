package metrics

import (
	"encoding/csv"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
)

// Dataset is a parsed evaluation CSV. Exactly one of HasScore /
// HasPred is normally set; a file may carry both columns.
type Dataset struct {
	YTrue    []int
	YScore   []float64
	YPred    []int
	HasScore bool
	HasPred  bool
}

// ReadCSVFile loads a dataset from a CSV file with a header row
// containing y_true plus y_score (probabilities in [0,1]) and/or
// y_pred (integer labels).
func ReadCSVFile(path string) (Dataset, error) {
	f, err := os.Open(path)
	if err != nil {
		return Dataset{}, err
	}
	defer f.Close()
	return ParseCSV(f)
}

// ParseCSV is ReadCSVFile over any reader.
func ParseCSV(r io.Reader) (Dataset, error) {
	rows, err := csv.NewReader(r).ReadAll()
	if err != nil {
		return Dataset{}, fmt.Errorf("metrics: reading CSV: %w", err)
	}
	if len(rows) < 2 {
		return Dataset{}, fmt.Errorf("metrics: CSV needs a header plus at least one data row")
	}
	col := map[string]int{}
	for i, name := range rows[0] {
		col[strings.ToLower(strings.TrimSpace(name))] = i
	}
	trueCol, ok := col["y_true"]
	if !ok {
		return Dataset{}, fmt.Errorf("metrics: CSV header %v has no y_true column", rows[0])
	}
	scoreCol, hasScore := col["y_score"]
	predCol, hasPred := col["y_pred"]
	if !hasScore && !hasPred {
		return Dataset{}, fmt.Errorf("metrics: CSV header %v needs a y_score or y_pred column", rows[0])
	}

	ds := Dataset{HasScore: hasScore, HasPred: hasPred}
	for ln, row := range rows[1:] {
		line := ln + 2 // 1-based, after the header
		if len(row) != len(rows[0]) {
			return Dataset{}, fmt.Errorf("metrics: line %d has %d fields, want %d", line, len(row), len(rows[0]))
		}
		label, err := strconv.Atoi(strings.TrimSpace(row[trueCol]))
		if err != nil {
			return Dataset{}, fmt.Errorf("metrics: line %d: y_true %q is not an integer", line, row[trueCol])
		}
		ds.YTrue = append(ds.YTrue, label)
		if hasScore {
			s, err := strconv.ParseFloat(strings.TrimSpace(row[scoreCol]), 64)
			if err != nil {
				return Dataset{}, fmt.Errorf("metrics: line %d: y_score %q is not a number", line, row[scoreCol])
			}
			if s < 0 || s > 1 {
				return Dataset{}, fmt.Errorf("metrics: line %d: y_score %v outside [0,1]", line, s)
			}
			ds.YScore = append(ds.YScore, s)
		}
		if hasPred {
			p, err := strconv.Atoi(strings.TrimSpace(row[predCol]))
			if err != nil {
				return Dataset{}, fmt.Errorf("metrics: line %d: y_pred %q is not an integer", line, row[predCol])
			}
			ds.YPred = append(ds.YPred, p)
		}
	}
	return ds, nil
}
