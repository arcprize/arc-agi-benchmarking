import json
import re
from typing import Callable, List, Optional

# Type hint for the provider's JSON extraction function (can be refined later)
ProviderJsonExtractor = Callable[[str], Optional[List[List[int]]]]

# --- Helper Parsing Functions: Can be added to as needed ---


def _is_non_empty_2d_list(value: object) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(row, list) for row in value)
    )


def backscan_json_parser(log_str: str) -> Optional[List[List[int]]]:
    """
    Extract the last valid JSON substring that matches the List[List] structure
    from the given log string by scanning backwards from the end.

    Parameters:
        log_str (str): The full log output text.

    Returns:
        The parsed List[List] object if found and valid, otherwise None.
    """
    stack: list[int] = []
    pairs: list[tuple[int, int]] = []
    for i, char in enumerate(log_str):
        if char == "[":
            stack.append(i)
        elif char == "]" and stack:
            pairs.append((stack.pop(), i))

    for start_idx, end_idx in reversed(pairs):
        json_candidate = log_str[start_idx : end_idx + 1]
        try:
            parsed_json = json.loads(json_candidate)
        except json.JSONDecodeError:
            continue

        if _is_non_empty_2d_list(parsed_json):
            return parsed_json

    return None


def _iter_boxed_contents(log_str: str) -> list[str]:
    contents: list[str] = []
    for match in re.finditer(r"\\boxed\{", log_str):
        start = match.end()
        depth = 1
        for idx in range(start, len(log_str)):
            char = log_str[idx]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    contents.append(log_str[start:idx])
                    break
    return contents


def extract_from_boxed(log_str: str) -> Optional[List[List[int]]]:
    """
    Extracts the last valid non-empty 2D JSON list from LaTeX-style \\boxed{}
    commands in a string, supporting nested braces.
    """
    for content in reversed(_iter_boxed_contents(log_str)):
        try:
            parsed_json = json.loads(content.strip())
        except json.JSONDecodeError:
            parsed_json = None
        if _is_non_empty_2d_list(parsed_json):
            return parsed_json
        fallback = backscan_json_parser(content)
        if _is_non_empty_2d_list(fallback):
            return fallback
    return None


# --- Main Parsing Orchestrator ---

def parse_and_validate_json(response: str) -> Optional[List[List[int]]]:
    """
    Orchestrates parsing by trying the provider extractor.
    Returns the parsed List[List[int]] or raises ValueError if validation fails.
    """
    parsing_attempts = [
        extract_from_boxed,
        backscan_json_parser
    ]

    for parser in parsing_attempts:
        result = parser(response)
        if result is not None:
            # Validate the structure: must be a non-empty list of lists
            if _is_non_empty_2d_list(result):
                return result # Return immediately on first success and validation
            else:
                # Raise error if structure is invalid, triggering retry in main loop
                raise ValueError(f"Parser {parser.__name__} produced invalid structure: {result!r}")

    # Raise an error here if no method works, triggering retry in main loop
    raise ValueError(f"Failed to parse response after all attempts: {response!r}")

if __name__ == "__main__":
    response = """### Summary and Final Answer:\nThe pattern transforms the input, which consists of two lists, into six lists in the output. Each of the first four output lists is constructed by repeating the original or reversed input lists three times. The fifth and sixth output lists are repetitions of the first and second output lists, respectively.\n\nFor the test input `[[3, 2], [7, 8]]`:\n1. The first input list `[3, 2]` is repeated three times to form the first output list.\n2. The second input list `[7, 8]` is repeated three times to form the second output list.\n3. The reversed first input list `[2, 3]` is repeated three times to form the third output list.\n4. The reversed second input list `[8, 7]` is repeated three times to form the fourth output list.\n5. The first output list is repeated as the fifth output list.\n6. The second output list is repeated as the sixth output list.\n\nThus, the output is:\n\n```python\n[[3, 2, 3, 2, 3, 2], [7, 8, 7, 8, 7, 8], [2, 3, 2, 3, 2, 3], [8, 7, 8, 7, 8, 7], [3, 2, 3, 2, 3, 2], [7, 8, 7, 8, 7, 8]]\n```\n\nFinal answer (formatted to match the training output style):\n\n```python\n[[3, 2, 3, 2, 3, 2], [7, 8, 7, 8, 7, 8], [2, 3, 2, 3, 2, 3], [8, 7, 8, 7, 8, 7], [3, 2, 3, 2, 3, 2], [7, 8, 7, 8, 7, 8]]\n```\n\n\\boxed{[[3, 2, 3, 2, 3, 2], [7, 8, 7, 8, 7, 8], [2, 3, 2, 3, 2, 3], [8, 7, 8, 7, 8, 7], [3, 2, 3, 2, 3, 2], [7, 8, 7, 8, 7, 8]]}'
"""
    print(parse_and_validate_json(response))
