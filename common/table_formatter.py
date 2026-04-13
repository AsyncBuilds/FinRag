"""
Structured table formatter for financial tables.

Replaces Docling's export_to_markdown() which produces ambiguous output when
spanning header cells get flattened. Uses Docling's TableData to build
unambiguous key-value output that LLMs can parse correctly.
"""

from __future__ import annotations

from typing import Optional


def format_table_structured(table_item, doc) -> str:
    """
    Format a Docling TableItem into an unambiguous text representation.

    Handles:
    - Multi-row spanning headers (e.g. "For the Years Ended Dec 31" over 2017/2016/2015)
    - Paired sub-columns ($ amount and % of revenue under the same year)
    - Simple tables with no spanning
    - Tables with no column headers at all
    - Row section labels (sub-headings within data rows)

    Falls back to export_to_markdown(doc) on any failure.
    """
    try:
        return _format_structured_inner(table_item, doc)
    except Exception:
        try:
            return table_item.export_to_markdown(doc)
        except Exception:
            return table_item.text if hasattr(table_item, "text") and table_item.text else ""


def _format_structured_inner(table_item, doc) -> str:
    data = table_item.data
    if data is None or not data.table_cells:
        return table_item.export_to_markdown(doc)

    grid = data.grid
    num_rows = data.num_rows
    num_cols = data.num_cols

    if num_rows == 0 or num_cols == 0:
        return table_item.export_to_markdown(doc)

    # Identify header rows vs data rows
    header_cells = [c for c in data.table_cells if c.column_header]
    if not header_cells:
        # No column headers: use simple format
        return _format_simple_table(data, grid, num_rows, num_cols)

    max_header_row = max(c.end_row_offset_idx for c in header_cells)
    data_start_row = max_header_row

    # Build column labels
    # For each data column, stack header text from top to bottom.
    # header_layers[col_idx] = list of (row_level, text, col_span) tuples
    header_layers = _build_header_layers(header_cells, num_cols)

    # Determine the row-header column(s) - typically column 0
    row_header_cols = _find_row_header_cols(data, data_start_row, num_cols)
    # Data columns are everything else
    data_col_indices = [c for c in range(num_cols) if c not in row_header_cols]

    if not data_col_indices:
        # All columns are row headers - just format as simple table
        return _format_simple_table(data, grid, num_rows, num_cols)

    # Build unique column labels
    col_labels = _resolve_column_labels(header_layers, data_col_indices, grid,
                                        data_start_row, num_rows)

    # Simple table shortcut
    # If every data column already has a unique 1-level label, use the simpler format
    if len(set(col_labels.values())) == len(data_col_indices):
        return _format_kv_table(
            grid, data_start_row, num_rows,
            row_header_cols, data_col_indices, col_labels,
        )

    # If labels still have duplicates after resolution, fall back to markdown
    return table_item.export_to_markdown(doc)


def _build_header_layers(header_cells, num_cols):
    """
    For each column index, collect all header texts that cover it,
    ordered by row index (top to bottom).

    Returns: dict[col_idx] -> list of (row_start, text, col_span)
    """
    layers = {c: [] for c in range(num_cols)}
    # Sort header cells by row then column
    sorted_cells = sorted(header_cells,
                          key=lambda c: (c.start_row_offset_idx, c.start_col_offset_idx))

    for cell in sorted_cells:
        text = cell.text.strip()
        if not text:
            continue
        for col in range(cell.start_col_offset_idx, cell.end_col_offset_idx):
            if col < num_cols:
                layers[col].append((
                    cell.start_row_offset_idx,
                    text,
                    cell.col_span,
                ))

    return layers


def _find_row_header_cols(data, data_start_row, num_cols):
    """
    Identify which columns serve as row headers.
    Typically column 0, but can include multiple columns.
    """
    row_header_cols = set()
    data_cells = [c for c in data.table_cells if not c.column_header]
    for cell in data_cells:
        if cell.row_header or cell.row_section:
            for col in range(cell.start_col_offset_idx, cell.end_col_offset_idx):
                row_header_cols.add(col)

    # If no explicit row_header flags, assume column 0 is the label column
    # (check if col 0 has mostly non-numeric text)
    if not row_header_cols:
        row_header_cols.add(0)

    return row_header_cols


def _resolve_column_labels(header_layers, data_col_indices, grid,
                           data_start_row, num_rows):
    """
    Build a unique label for each data column by analyzing header layers
    and, for paired sub-columns, adding ($) or (%) suffixes.

    Returns: dict[col_idx] -> label_string
    """
    # Prune header layers that are identical across ALL data columns
    # (these are table-wide annotations like "in millions" or "Year Ended Dec 31")
    pruned_layers = {}
    for col in data_col_indices:
        pruned_layers[col] = list(header_layers.get(col, []))

    if len(data_col_indices) > 1:
        # Find layers at each row level that are the same across all data cols
        # Collect all row levels present
        all_row_levels = set()
        for col in data_col_indices:
            for (row_start, text, span) in pruned_layers[col]:
                all_row_levels.add(row_start)

        uniform_rows = set()
        for row_level in all_row_levels:
            texts_at_level = set()
            all_have_it = True
            for col in data_col_indices:
                found = [t for (r, t, s) in pruned_layers[col] if r == row_level]
                if found:
                    texts_at_level.add(found[0])
                else:
                    all_have_it = False
            if all_have_it and len(texts_at_level) == 1:
                uniform_rows.add(row_level)

        # Remove uniform rows from all columns (keep at least one layer per col)
        for col in data_col_indices:
            remaining = [(r, t, s) for (r, t, s) in pruned_layers[col]
                         if r not in uniform_rows]
            if remaining:
                pruned_layers[col] = remaining
            # else: keep original (all layers were uniform - rare edge case)

    # Use pruned layers from here on
    effective_layers = pruned_layers

    # First pass: get the bottom-most (most specific) header for each column
    raw_labels = {}
    for col in data_col_indices:
        layers = effective_layers.get(col, [])
        if layers:
            # Use the deepest (last) layer as the primary label
            raw_labels[col] = layers[-1][1]
        else:
            raw_labels[col] = f"Col{col}"

    # Check for duplicate labels among data columns
    label_counts = {}
    for col in data_col_indices:
        lbl = raw_labels[col]
        label_counts.setdefault(lbl, []).append(col)

    # If no duplicates, we're done
    if all(len(cols) == 1 for cols in label_counts.values()):
        return raw_labels

    # Duplicates exist - try parent-based disambiguation first, then $ / %
    col_labels = {}
    for lbl, cols in label_counts.items():
        if len(cols) == 1:
            col_labels[cols[0]] = lbl
            continue

        # First try: use parent headers to disambiguate
        resolved = _disambiguate_with_parents(cols, effective_layers, grid,
                                              data_start_row, num_rows)
        if resolved:
            col_labels.update(resolved)
            continue

        # Second try: for pairs, use $ / % detection
        if len(cols) == 2:
            suffixes = _detect_dollar_pct_pair(cols[0], cols[1], grid,
                                               data_start_row, num_rows)
            if suffixes:
                col_labels[cols[0]] = f"{lbl} ({suffixes[0]})"
                col_labels[cols[1]] = f"{lbl} ({suffixes[1]})"
                continue

        # Last resort: append column position
        for i, c in enumerate(cols):
            col_labels[c] = f"{lbl} ({i+1})"

    return col_labels


def _detect_dollar_pct_pair(col_a, col_b, grid, data_start_row, num_rows):
    """
    For two adjacent columns with the same header, check if one is $ amounts
    and the other is percentages.

    Returns: (suffix_a, suffix_b) like ("$", "%") or None if can't determine.
    """
    a_dollar = 0
    a_pct = 0
    b_dollar = 0
    b_pct = 0

    sample_count = 0
    for r in range(data_start_row, num_rows):
        if r >= len(grid):
            break
        row = grid[r]
        if col_a >= len(row) or col_b >= len(row):
            continue

        text_a = row[col_a].text.strip() if row[col_a] else ""
        text_b = row[col_b].text.strip() if row[col_b] else ""

        # Skip empty / section-header rows
        if not text_a and not text_b:
            continue

        sample_count += 1

        if "$" in text_a:
            a_dollar += 1
        if "%" in text_a:
            a_pct += 1
        if "$" in text_b:
            b_dollar += 1
        if "%" in text_b:
            b_pct += 1

    if sample_count == 0:
        return None

    # Heuristic: if one column has significantly more $ and the other has %
    if a_dollar > a_pct and b_pct > b_dollar:
        return ("$", "%")
    if a_pct > a_dollar and b_dollar > b_pct:
        return ("%", "$")

    # Only use positional fallback if there's actual evidence of mixed types
    # (at least one column has $ or % signs)
    has_any_marker = (a_dollar + a_pct + b_dollar + b_pct) > 0
    if has_any_marker:
        # Some markers but not clearly split - use position heuristic
        if col_a < col_b:
            return ("$", "%")
        return ("%", "$")

    # No $ or % signs at all - can't determine, return None
    return None


def _abbreviate_header(text):
    """
    Shorten verbose header text common in financial tables.
    E.g. "For the Years Ended December 31, 2017" -> "FY 2017"
         "Increase / (decrease) 2017 v 2016" -> "Change 2017 v 2016"
    """
    import re

    t = text.strip()

    # "For the Year(s) Ended <month> <day>, <year>" -> "FY <year>"
    m = re.search(r"[Ff]or the [Yy]ears?\s+[Ee]nded\b.*?(\d{4})", t)
    if m:
        return f"FY {m.group(1)}"

    # "Increase / (decrease) ..." -> "Change ..."
    m = re.match(r"[Ii]ncrease\s*/?\s*\(?[Dd]ecrease\)?\s*(.*)", t)
    if m:
        return f"Change {m.group(1).strip()}"

    # "As of December 31, 2017" -> "As of 2017"
    m = re.search(r"[Aa]s of\b.*?(\d{4})", t)
    if m:
        return f"As of {m.group(1)}"

    # If still long, truncate
    if len(t) > 30:
        # Try to extract a year
        years = re.findall(r"\d{4}", t)
        if years:
            return t[:25].strip() + "..."

    return t


def _disambiguate_with_parents(cols, header_layers, grid,
                                data_start_row, num_rows):
    """
    For a group of columns with identical bottom-level headers, try to
    use parent (higher-level) headers to create unique labels.
    Also applies $ / % detection for sub-column pairs.
    """
    # Get the bottom label (same for all cols in the group)
    bottom_label = None
    for col in cols:
        layers = header_layers.get(col, [])
        if layers:
            bottom_label = layers[-1][1]
            break

    if bottom_label is None:
        return None

    # Group columns by their parent header (one level up from bottom)
    parent_groups = {}
    for col in cols:
        layers = header_layers.get(col, [])
        if len(layers) >= 2:
            parent_text = layers[-2][1]
        else:
            parent_text = ""
        parent_groups.setdefault(parent_text, []).append(col)

    # If all columns share the same parent, we can't disambiguate here
    if len(parent_groups) <= 1:
        return None

    # Parents differ - use abbreviated parent as prefix
    result = {}

    # Check if each parent group has exactly one column (clean split)
    if all(len(v) == 1 for v in parent_groups.values()):
        for parent, group_cols in parent_groups.items():
            if parent:
                abbrev = _abbreviate_header(parent)
                result[group_cols[0]] = f"{abbrev} - {bottom_label}"
            else:
                result[group_cols[0]] = bottom_label
        return result

    # Parent groups have multiple columns each - apply $ / % within groups
    for parent, group_cols in parent_groups.items():
        abbrev = _abbreviate_header(parent) if parent else bottom_label
        if len(group_cols) == 2:
            suffixes = _detect_dollar_pct_pair(
                group_cols[0], group_cols[1], grid, data_start_row, num_rows
            )
            if suffixes:
                result[group_cols[0]] = f"{abbrev} ({suffixes[0]})"
                result[group_cols[1]] = f"{abbrev} ({suffixes[1]})"
                continue

        # Fall back to positional numbering within parent group
        for i, c in enumerate(group_cols):
            if len(group_cols) == 1:
                result[c] = abbrev
            else:
                result[c] = f"{abbrev} ({i+1})"

    return result if len(result) == len(cols) else None


def _format_kv_table(grid, data_start_row, num_rows,
                     row_header_cols, data_col_indices, col_labels):
    """
    Format the table as key-value pairs.

    Output format:
    Columns: 2017 | 2016 | 2015
    Product sales: 2017: $2,110 | 2016: $2,196 | 2015: $2,447
    """
    lines = []

    # Column header line
    ordered_labels = [col_labels[c] for c in data_col_indices]
    lines.append(f"Columns: {' | '.join(ordered_labels)}")
    lines.append("")

    # Data rows
    for r in range(data_start_row, num_rows):
        if r >= len(grid):
            break
        row = grid[r]

        # Get row label from row_header columns
        row_label_parts = []
        for hc in sorted(row_header_cols):
            if hc < len(row) and row[hc]:
                text = row[hc].text.strip()
                if text:
                    row_label_parts.append(text)
        row_label = " ".join(row_label_parts)

        # Get data values
        values = []
        has_any_value = False
        for col in data_col_indices:
            if col < len(row) and row[col]:
                val = row[col].text.strip()
            else:
                val = ""
            values.append(val)
            if val:
                has_any_value = True

        if not row_label and not has_any_value:
            continue

        # Row section (sub-heading) with no data values
        if row_label and not has_any_value:
            lines.append(row_label)
            continue

        # Build the key-value pairs
        kv_parts = []
        for col, val in zip(data_col_indices, values):
            label = col_labels[col]
            kv_parts.append(f"{label}: {val}")

        if row_label:
            lines.append(f"{row_label}: {' | '.join(kv_parts)}")
        else:
            # Row with data but no label (rare, could be a total row)
            lines.append(f"{'  '}{' | '.join(kv_parts)}")

    return "\n".join(lines)


def _format_simple_table(data, grid, num_rows, num_cols):
    """
    Format a simple table (no column headers, or all row-headers)
    as aligned key-value lines.
    """
    lines = []
    for r in range(num_rows):
        if r >= len(grid):
            break
        row = grid[r]
        parts = []
        for c in range(num_cols):
            if c < len(row) and row[c]:
                parts.append(row[c].text.strip())
            else:
                parts.append("")
        # Filter out all-empty rows
        if any(parts):
            lines.append(" | ".join(parts))

    return "\n".join(lines)
