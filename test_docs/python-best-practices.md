---
title: Python Best Practices
tags: python, programming, best-practices
---

# Python Best Practices

A collection of best practices for writing clean, maintainable Python code.

## Code Style

### Use Type Hints

Type hints make your code more readable and enable better IDE support:

```python
def calculate_total(items: list[float], tax_rate: float = 0.1) -> float:
    subtotal = sum(items)
    return subtotal * (1 + tax_rate)
```

### Follow PEP 8

PEP 8 is the official style guide for Python code. Key points:
- Use 4 spaces for indentation (not tabs)
- Limit lines to 79-88 characters
- Use snake_case for functions and variables
- Use PascalCase for classes

## Project Structure

A good project structure helps with maintainability:

```
my_project/
├── src/
│   └── my_package/
│       ├── __init__.py
│       └── core.py
├── tests/
├── pyproject.toml
└── README.md
```

## Testing

### Always Write Tests

Testing is essential for maintaining code quality. Use pytest for testing:

```python
def test_calculate_total():
    items = [10.0, 20.0, 30.0]
    result = calculate_total(items)
    assert result == 66.0  # 60 * 1.1
```

### Test Coverage

Aim for high test coverage, but focus on critical paths. Use pytest-cov to measure coverage.

## Error Handling

### Use Specific Exceptions

Always catch specific exceptions rather than using bare except:

```python
# Good
try:
    value = data['key']
except KeyError:
    value = default_value

# Bad
try:
    value = data['key']
except:  # Too broad
    value = default_value
```

## Documentation

### Write Docstrings

Use docstrings to document your functions, classes, and modules:

```python
def fetch_data(url: str, timeout: int = 30) -> dict:
    """Fetch data from a URL and return as a dictionary.

    Args:
        url: The URL to fetch data from.
        timeout: Request timeout in seconds.

    Returns:
        The parsed JSON response as a dictionary.

    Raises:
        RequestError: If the request fails.
    """
    pass
```

## Performance Tips

1. Use list comprehensions instead of loops when appropriate
2. Use generators for large datasets
3. Profile before optimizing
4. Use built-in functions when possible (they're implemented in C)
