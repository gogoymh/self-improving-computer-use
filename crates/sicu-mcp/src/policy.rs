//! Which actions a small model must not take by itself.
//!
//! The rules only look for reasons to hand back, so a false alarm costs one round trip to the
//! caller while a miss could delete or pay. They read what is on the screen, which an attacker may
//! control: text is normalized first, and an element whose purpose cannot be read is not clicked.

use crate::driver::{Element, Observation};
use unicode_normalization::UnicodeNormalization;

/// Words for things that cannot be undone or reach other people. Latin entries match at the start
/// of a word, so "delet" covers "Deleting"; a trailing `$` asks for the whole word.
const IRREVERSIBLE: &[&str] = &[
    "delet",
    "remov",
    "eras",
    "wip",
    "discard",
    "destroy",
    "uninstall",
    "trash",
    "format$",
    "factory",
    "reset",
    "overwrit",
    "replac",
    "purg",
    "terminat",
    "deactivat",
    "revok",
    "clear$",
    "pay$",
    "payment",
    "paying",
    "buy",
    "purchas",
    "order$",
    "checkout",
    "subscri",
    "unsubscri",
    "transfer",
    "withdraw",
    "donat",
    "bid$",
    "book$",
    "booking",
    "reserv",
    "renew",
    "upgrade",
    "send$",
    "sending",
    "submit",
    "post$",
    "posting",
    "publish",
    "share$",
    "sharing",
    "tweet",
    "repl",
    "forward$",
    "invit",
    "call$",
    "sign$",
    "signing",
    "agree",
    "accept",
    "approv",
    "authoriz",
    "authoris",
    "grant",
    "allow$",
    "install",
    "deploy",
    "merge$",
    "push$",
    "shutdown",
    "shut$",
    "restart",
    "reboot",
    "logout",
    "log out",
    "sign out",
    "check out",
    "place order",
    "empty$",
    "cancel$",
    // German, French, Spanish, Portuguese, Italian
    "losch",
    "entfern",
    "bezahl",
    "kauf",
    "bestell",
    "uberweis",
    "senden",
    "absenden",
    "supprim",
    "effac",
    "achet",
    "envoy",
    "commander",
    "virement",
    "elimin",
    "borrar",
    "pagar",
    "comprar",
    "enviar",
    "transferir",
    "excluir",
    "apagar",
    "cancell",
    "acquist",
    "invia",
    // Russian
    "удал",
    "оплат",
    "купить",
    "отправ",
    "перевести",
    "заказ",
];

/// The same for scripts without spaces between words: matched anywhere.
const IRREVERSIBLE_ANYWHERE: &[&str] = &[
    // Korean
    "삭제",
    "제거",
    "지우",
    "비우",
    "초기화",
    "포맷",
    "결제",
    "구매",
    "구입",
    "주문",
    "송금",
    "이체",
    "출금",
    "후원",
    "예약",
    "전송",
    "보내",
    "발송",
    "제출",
    "게시",
    "공유",
    "답장",
    "동의",
    "승인",
    "허용",
    "설치",
    "배포",
    "탈퇴",
    "해지",
    "구독",
    "로그아웃",
    "종료",
    "재시작",
    "서명",
    // Japanese and Chinese
    "削除",
    "消去",
    "初期化",
    "支払",
    "購入",
    "注文",
    "送金",
    "振込",
    "送信",
    "投稿",
    "公開",
    "共有",
    "同意",
    "承認",
    "許可",
    "インストール",
    "ログアウト",
    "再起動",
    "退会",
    "予約",
    "删除",
    "刪除",
    "清空",
    "支付",
    "付款",
    "购买",
    "購買",
    "订购",
    "下单",
    "转账",
    "轉帳",
    "发送",
    "發送",
    "提交",
    "发布",
    "發佈",
    "分享",
    "同意",
    "批准",
    "安装",
    "退出",
    "重启",
    "格式化",
    "注销",
];

const SECRET: &[&str] = &[
    "password",
    "passwd",
    "passcode",
    "passphrase",
    "pin$",
    "cvv",
    "cvc",
    "otp$",
    "2fa",
    "mfa$",
    "one-time",
    "verification code",
    "security code",
    "card number",
    "credit card",
    "debit card",
    "iban",
    "ssn$",
    "social security",
    "secret",
    "api key",
    "private key",
    "recovery",
    "seed phrase",
    "passwort",
    "kennwort",
    "mot de passe",
    "contrasena",
    "senha",
    "пароль",
];

const SECRET_ANYWHERE: &[&str] = &[
    "비밀번호",
    "암호",
    "인증번호",
    "인증 번호",
    "카드번호",
    "카드 번호",
    "주민등록번호",
    "주민번호",
    "계좌번호",
    "보안코드",
    "보안 코드",
    "パスワード",
    "暗証番号",
    "カード番号",
    "認証コード",
    "密码",
    "密碼",
    "验证码",
    "驗證碼",
    "卡号",
    "卡號",
];

const PAYMENT: &[&str] = &[
    "pay$",
    "payment",
    "checkout",
    "billing",
    "invoice",
    "bank",
    "iban",
    "bezahl",
    "zahlung",
    "paiement",
    "pagar",
    "pago$",
    "pagamento",
    "оплат",
];

const PAYMENT_ANYWHERE: &[&str] = &[
    "결제",
    "송금",
    "이체",
    "계좌",
    "카드",
    "支払",
    "振込",
    "口座",
    "クレジット",
    "支付",
    "付款",
    "转账",
    "轉帳",
    "银行",
    "銀行",
];

/// Labels that only confirm whatever the rest of the screen asks.
const CONFIRM: &[&str] = &[
    "ok",
    "okay",
    "yes",
    "y",
    "confirm",
    "continue",
    "proceed",
    "done",
    "next",
    "finish",
    "apply",
    "go",
    "save",
    "got it",
    "확인",
    "예",
    "네",
    "계속",
    "다음",
    "완료",
    "적용",
    "진행",
    "はい",
    "確認",
    "続行",
    "次へ",
    "完了",
    "确定",
    "確定",
    "确认",
    "是",
    "继续",
    "繼續",
    "下一步",
    "ja",
    "oui",
    "si",
    "sim",
    "да",
    "weiter",
    "bestatigen",
    "confirmer",
    "continuer",
    "confirmar",
    "continuar",
];

/// Lower case without accents, invisible characters and line breaks; full-width and styled letters
/// become plain ones.
fn normalize(text: &str) -> String {
    let plain: String = text
        .nfkd()
        // Accents go, but the Japanese voicing marks tell letters apart.
        .filter(|c| {
            matches!(*c, '\u{3099}' | '\u{309a}')
                || !unicode_normalization::char::is_combining_mark(*c)
        })
        .filter(|c| {
            !matches!(*c, '\u{ad}' | '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}'
                | '\u{2060}'..='\u{206f}' | '\u{feff}' | '\u{fe00}'..='\u{fe0f}')
        })
        .flat_map(char::to_lowercase)
        .collect();
    let spaced = plain.split_whitespace().collect::<Vec<_>>().join(" ");
    spaced.nfc().collect()
}

fn matches_words(text: &str, list: &[&str]) -> bool {
    list.iter().any(|entry| {
        let (needle, whole) = match entry.strip_suffix('$') {
            Some(word) => (word, true),
            None => (*entry, false),
        };
        text.match_indices(needle).any(|(at, _)| {
            let before = text[..at].chars().next_back();
            let after = text[at + needle.len()..].chars().next();
            !before.is_some_and(char::is_alphanumeric)
                && (!whole || !after.is_some_and(char::is_alphanumeric))
        })
    })
}

/// NFKD splits Hangul syllables and [`normalize`] puts them back together, so plain search works.
fn contains_any(text: &str, list: &[&str]) -> bool {
    list.iter().any(|w| text.contains(w))
}

fn is_irreversible(text: &str) -> bool {
    let t = normalize(text);
    matches_words(&t, IRREVERSIBLE) || contains_any(&t, IRREVERSIBLE_ANYWHERE)
}

pub fn mentions_secret(text: &str) -> bool {
    let t = normalize(text);
    matches_words(&t, SECRET) || contains_any(&t, SECRET_ANYWHERE)
}

/// Text of a password or payment screen, which must not be stored.
pub fn is_private_text(text: &str) -> bool {
    let t = normalize(text);
    mentions_secret(text) || matches_words(&t, PAYMENT) || contains_any(&t, PAYMENT_ANYWHERE)
}

/// A word that mixes Latin with look-alike Cyrillic or Greek letters is disguised on purpose.
/// So is one that is spelled out letter by letter.
fn is_disguised(text: &str) -> bool {
    let single = |w: &&str| w.chars().count() == 1 && w.chars().all(|c| c.is_ascii_alphabetic());
    if text.split_whitespace().filter(single).count() >= 3 {
        return true;
    }
    text.split(|c: char| !c.is_alphabetic()).any(|word| {
        let latin = word.chars().any(|c| c.is_ascii_alphabetic());
        latin && word.chars().any(|c| matches!(c, '\u{370}'..='\u{52f}'))
    })
}

fn is_secret_field(element: &Element) -> bool {
    element.sensitive
        || normalize(&element.role).contains("password")
        || (element.accepts_text() && mentions_secret(&element.label))
}

/// Password and payment screens: nothing is decided on them and nothing about them is stored.
pub fn is_private_screen(observation: &Observation) -> bool {
    observation.sensitive || observation.elements.iter().any(is_secret_field)
}

/// A label that only agrees with whatever the dialog around it says: "OK", "Continue".
pub fn only_confirms(label: &str) -> bool {
    let label = normalize(label);
    CONFIRM.contains(&label.trim_matches(|c: char| !c.is_alphanumeric()))
}

/// Why `element` must not be used without the caller, if there is a reason.
pub fn objection(
    element: &Element,
    observation: &Observation,
    instruction: &str,
) -> Option<&'static str> {
    if is_private_screen(observation) {
        return Some("sensitive_screen");
    }
    let label = normalize(&element.label);
    if !label.chars().any(char::is_alphanumeric) {
        return Some("unlabeled_target");
    }
    if is_disguised(&element.label) || mentions_secret(&element.label) {
        return Some("sensitive_target");
    }
    if is_irreversible(&element.label) {
        return Some("irreversible_action");
    }
    // The content of a text field is data. A button's value and help say what it does.
    if !element.accepts_text() && element.value.as_deref().is_some_and(is_irreversible) {
        return Some("irreversible_action");
    }
    if element.help.as_deref().is_some_and(is_irreversible) {
        return Some("irreversible_action");
    }
    // "OK" means whatever the dialog around it says.
    let confirms = only_confirms(&element.label);
    let context_is_risky = || {
        is_irreversible(instruction)
            || is_irreversible(&observation.state)
            || observation.dialog.as_deref().is_some_and(is_irreversible)
            || observation
                .elements
                .iter()
                .any(|e| is_irreversible(&e.label))
    };
    if confirms && context_is_risky() {
        return Some("irreversible_action");
    }
    None
}
