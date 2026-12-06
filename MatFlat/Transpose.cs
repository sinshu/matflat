using System;

namespace MatFlat
{
    /// <summary>
    /// Specifies the matrix transposition.
    /// </summary>
    public enum Transpose : int
    {
        /// <summary>
        /// Does not transpose the matrix.
        /// </summary>
        NoTrans = 111,

        /// <summary>
        /// Transposes the matrix.
        /// </summary>
        Trans = 112,

        /// <summary>
        /// Conjugates and transposes the matrix.
        /// </summary>
        ConjTrans = 113,

        /// <summary>
        /// Conjugates the matrix without transposition.
        /// </summary>
        ConjNoTrans = 114,
    }
}
