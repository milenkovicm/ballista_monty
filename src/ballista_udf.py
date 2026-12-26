from pyarrow import Array


def row_udf(function=None, *, skip_nulls=True):
    """Makes a function which works with python values usable with arrays, calling it for each row.

    If any of the arguments is null the result is null, and the function is not called.
    Use `@row_udf(skip_nulls=False)` to get `None` instead.
    """

    def decorate(function):
        def call(*arguments):
            lengths = [a.length for a in arguments if isinstance(a, Array)]
            if not lengths:
                # called from another python function, or has no arguments
                return function(*arguments)

            columns = [a.to_pylist() if isinstance(a, Array) else [a] * lengths[0] for a in arguments]
            if len(columns) == 1:
                return [None if skip_nulls and value is None else function(value) for value in columns[0]]
            return [
                None if skip_nulls and None in row else function(*row)
                for row in zip(*columns, strict=True)
            ]

        return call

    return decorate if function is None else decorate(function)
