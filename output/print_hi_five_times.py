# Script to print 'HI' five times
def print_hi(n):
    """
    Prints 'HI' n times.

    Args:
        n (int): The number of times to print 'HI'.
    """
    for _ in range(n):
        print('HI')

def main():
    print_hi(5)

if __name__ == "__main__":
    main()