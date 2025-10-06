from functools import wraps
import signal
import numpy as np

# Define some useful types for numpy arrays with generic shapes
type MatFloat[N:int, M:int] = np.ndarray[
    tuple[N, M],
    np.dtype[np.floating],
]

type MatInt[N:int, M:int] = np.ndarray[
    tuple[N, M],
    np.dtype[np.int_],
]

type MatBool[N:int, M:int] = np.ndarray[
    tuple[N, M],
    np.dtype[np.bool_],
]

type VecFloat[N:int] = np.ndarray[
    tuple[N,],
    np.dtype[np.floating],
]

type VecInt[N:int] = np.ndarray[
    tuple[N,],
    np.dtype[np.int_],
]

# Define a timeout decorator that works with joblib
def timeout(seconds):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Define what happens when the signal is received
            def handle_timeout(signum, frame):
                raise TimeoutError(f"Function {func.__name__} timed out after {seconds} seconds")
            
            # Set the timeout handler
            original_handler = signal.signal(signal.SIGALRM, handle_timeout)
            signal.alarm(seconds)
            
            try:
                result = func(*args, **kwargs)
            finally:
                # Reset the alarm and restore original handler
                signal.alarm(0)
                signal.signal(signal.SIGALRM, original_handler)
            
            return result
        return wrapper
    return decorator


# from https://gist.github.com/tomshaffner/7a2df7f9ec6b1be33dd0413897125683

def get_prop_type(value, key=None):
    """
    Performs typing and value conversion for the graph_tool PropertyMap class.
    If a key is provided, it also ensures the key is in a format that can be
    used with the PropertyMap. Returns a tuple, (type name, value, key)
    """
    if isinstance(key, str):
        # Encode the key as utf-8
        key = key.encode('utf-8', errors='replace')

    # Deal with the value
    if isinstance(value, bool):
        tname = 'bool'

    elif isinstance(value, int):
        tname = 'float'
        value = float(value)

    elif isinstance(value, float):
        tname = 'float'

    elif isinstance(value, str):
        tname = 'string'
        value = value.encode('utf-8', errors='replace')

    elif isinstance(value, dict):
        tname = 'object'

    else:
        tname = 'string'
        value = str(value)
        
    #If key is a byte value, decode it to string
    try:
        key = key.decode('utf-8')
    except AttributeError:
        pass

    return tname, value, key

