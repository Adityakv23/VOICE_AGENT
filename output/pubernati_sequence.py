# The Pubernati sequence is a series of numbers where each term is the sum of the two preceding ones, 
# starting from 0 and 1. This script prints the Pubernati sequence to the console.

def pubernati_sequence(n):
    """
    Generate the Pubernati sequence up to the nth term.

    Args:
        n (int): The number of terms in the sequence.

    Returns:
        list: A list of integers representing the Pubernati sequence.
    """
    if n <= 0:
        return []
    elif n == 1:
        return [0]
    elif n == 2:
        return [0, 1]
    else:
        sequence = [0, 1]
        while len(sequence) < n:
            sequence.append(sequence[-1] + sequence[-2])
        return sequence

def main():
    n = 10  # Change this to print a different number of terms
    print("Pubernati sequence up to {} terms:".format(n))
    print(pubernati_sequence(n))

if __name__ == "__main__":
    main()