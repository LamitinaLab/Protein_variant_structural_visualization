"""Conservative chemistry descriptions; no mutant model or pathogenicity claim."""
from __future__ import annotations

PROPERTIES={
    'A':('alanine','nonpolar','neutral'), 'C':('cysteine','polar thiol','neutral'),
    'D':('aspartate','acidic','negative'), 'E':('glutamate','acidic','negative'),
    'F':('phenylalanine','aromatic','neutral'), 'G':('glycine','no side chain','neutral'),
    'H':('histidine','imidazole','protonation dependent'), 'I':('isoleucine','nonpolar','neutral'),
    'K':('lysine','basic','positive'), 'L':('leucine','nonpolar','neutral'),
    'M':('methionine','nonpolar sulfur','neutral'), 'N':('asparagine','polar amide','neutral'),
    'P':('proline','cyclic','neutral'), 'Q':('glutamine','polar amide','neutral'),
    'R':('arginine','basic guanidinium','positive'), 'S':('serine','polar hydroxyl','neutral'),
    'T':('threonine','polar hydroxyl','neutral'), 'V':('valine','nonpolar','neutral'),
    'W':('tryptophan','aromatic','neutral'), 'Y':('tyrosine','aromatic hydroxyl','neutral'),
}


def describe_substitution(reference,alternate):
    """Give a restrained biochemical comparison, independent of structure."""
    if reference not in PROPERTIES or alternate not in PROPERTIES or reference==alternate:
        raise ValueError('Use two different standard one-letter amino acids.')
    before=PROPERTIES[reference];after=PROPERTIES[alternate]
    charge=(f'Charge changes from {before[2]} to {after[2]}; '
        if before[2]!=after[2] else f'Both are generally {before[2]}; ')
    chemistry=f'{before[0]} ({before[1]}) → {after[0]} ({after[1]}). {charge}'
    if alternate=='H' or reference=='H':
        chemistry+='Histidine interactions depend on protonation state and side-chain orientation. '
    chemistry+='Any local structural or functional effect remains a hypothesis without mutant or experimental evidence.'
    return dict(reference_name=before[0],alternate_name=after[0],reference_charge=before[2],
        alternate_charge=after[2],interpretation=chemistry)
