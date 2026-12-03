//! Native spectral encoder fit, transform, and affine export.

use super::*;

/// Settings shared by the two native spectral encoders.
#[derive(Debug, Clone, Copy)]
pub struct SpectralEncodingOptions {
    pub kind: SpectralEncodingKind,
    pub width: i32,
    pub rank: i32,
    pub overlap: f64,
    pub standardize: bool,
    pub snv: bool,
    pub iterations: i32,
    pub tolerance: f64,
}

#[derive(Debug, Clone, Copy)]
#[repr(i32)]
pub enum SpectralEncodingKind {
    Lvse = 0,
    Gcu = 1,
}

impl SpectralEncodingOptions {
    pub fn new(kind: SpectralEncodingKind) -> Self {
        Self {
            kind,
            width: 64,
            rank: match kind {
                SpectralEncodingKind::Lvse => 4,
                SpectralEncodingKind::Gcu => 16,
            },
            overlap: 0.0,
            standardize: true,
            snv: false,
            iterations: 60,
            tolerance: 1e-3,
        }
    }
}

/// A fitted spectral encoder owns its state. A failed refit preserves that state.
pub struct SpectralEncoder {
    raw: NonNull<SpectralEncoderRaw>,
    features: usize,
}

impl SpectralEncoder {
    pub fn new(opts: SpectralEncodingOptions) -> Result<Self, Error> {
        ensure_abi()?;
        let mut raw = ptr::null_mut();
        check(
            unsafe {
                n4m_decomposition_spectral_create(
                    opts.kind as i32,
                    opts.width,
                    opts.rank,
                    opts.overlap,
                    i32::from(opts.standardize),
                    i32::from(opts.snv),
                    opts.iterations,
                    opts.tolerance,
                    &mut raw,
                )
            },
            None,
        )?;
        Ok(Self {
            raw: NonNull::new(raw).ok_or_else(|| error(255, None))?,
            features: 0,
        })
    }

    pub fn fit(&mut self, x: MatrixRef<'_>) -> Result<(), Error> {
        check(
            unsafe { n4m_decomposition_spectral_fit(self.raw.as_ptr(), x.raw()) },
            None,
        )?;
        self.features = x.cols();
        Ok(())
    }

    pub fn output_cols(&self) -> Result<usize, Error> {
        let mut cols = 0;
        check(
            unsafe { n4m_decomposition_spectral_output_cols(self.raw.as_ptr(), &mut cols) },
            None,
        )?;
        usize::try_from(cols)
            .map_err(|_| invalid("spectral output column count exceeds address space"))
    }

    pub fn transform(&self, x: MatrixRef<'_>) -> Result<Matrix, Error> {
        let (out, view) = output_matrix(x.rows(), self.output_cols()?)?;
        check(
            unsafe { n4m_decomposition_spectral_transform(self.raw.as_ptr(), x.raw(), view) },
            None,
        )?;
        Ok(out)
    }

    /// The LVSE operator has shape output by feature. Its row-wise dot
    /// products plus the offset reproduce the transform without SNV.
    pub fn export_affine(&self) -> Result<(Matrix, Vec<f64>), Error> {
        let cols = self.output_cols()?;
        let (operator, op_view) = output_matrix(cols, self.features)?;
        let (offset, offset_view) = output_matrix(1, cols)?;
        check(
            unsafe {
                n4m_decomposition_spectral_export_affine(self.raw.as_ptr(), op_view, offset_view)
            },
            None,
        )?;
        Ok((operator, offset.data))
    }
}

impl Drop for SpectralEncoder {
    fn drop(&mut self) {
        unsafe { n4m_decomposition_spectral_destroy(self.raw.as_ptr()) }
    }
}

pub(super) fn output_matrix(rows: usize, cols: usize) -> Result<(Matrix, MatrixView), Error> {
    let count = rows
        .checked_mul(cols)
        .ok_or_else(|| invalid("matrix dimensions overflow"))?;
    let mut data = Vec::new();
    data.try_reserve_exact(count)
        .map_err(|err| invalid(format!("matrix output allocation: {err}")))?;
    data.resize(count, 0.0);
    let view = MatrixView {
        data: data.as_mut_ptr().cast(),
        rows: rows as i64,
        cols: cols as i64,
        row_stride: cols as i64,
        col_stride: 1,
        dtype: 1,
        reserved0: 0,
    };
    Ok((Matrix { rows, cols, data }, view))
}
